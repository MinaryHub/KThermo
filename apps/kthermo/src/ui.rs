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
use kthermo_core::cfd3d::{solve_cfd_3d_navier_stokes, Cfd3DSolution};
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
    import_cad_assembly_with_unit, BatteryColdplateSpec, BodyPart, CadLengthUnit, ContactInterface,
    FaceBoundaryKind, FaceBoundaryPatch, FaceSide, HeatLoadProfile, ThermalPreset3D, ThermalProbe,
    ThermalScene3D, TriMesh, VolumeShape,
};
use kthermo_core::project::{
    autosave_path, load_autosave, write_autosave, KThermoProject, KreateThermalAssignment,
    RecentProjectEntry, PROJECT_SCHEMA_VERSION,
};
#[cfg(not(target_os = "android"))]
use kthermo_core::project::{
    load_project, load_recent_projects, record_recent_project, save_project,
};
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
    solve_thermal_3d, solve_thermal_3d_with_progress, AuditVerdict, ClosedLoopOptResult,
    MeshConvergenceStudy, ThermalSolution3D,
};
#[cfg(not(target_os = "android"))]
use kthermo_core::updater::open_path_in_os;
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
    push_battery_coldplate_to_kreate, push_flow_overlay_to_kreate, push_heat_exchanger_to_kreate,
    push_heatsink_to_kreate, push_hotspot_markers_to_kreate, push_thermal_colors_to_kreate,
    push_thermal_glb_to_kreate, push_topology_to_kreate, push_warped_glb_to_kreate,
    KreateContactPair, KreateEndpoint, KreateObjectSummary, KreateSceneSnapshot,
};
use kthermo_kreate::collab_link::{
    KreateSessionEvent, KreateSessionLink, KREATE_COLLAB_DEFAULT_PORT,
};
use kthermo_kreate::native_io::{is_kreate_native_extension, load_kreate_or_cad_file};

use crate::design_advice::{
    lost_heat_w, propose_designs, quick_scene, rebuild_heatsink_scene, steady_peak_c,
    AutoTuneCandidate, AutoTuneOutcome, AutoTuneRequest, CoolingFix,
};
use crate::i18n::{
    colormap_label, ContactConditionPreset, CoolingEnvironmentPreset, CycleMachineGradePreset,
    Lang, SolverAccuracyPreset, SurfaceFinishPreset, UxLevel, WorkspaceTab,
};
use crate::plots::{
    draw_colorbar_overlay, draw_cycle_diagram, draw_doe_comparison_chart, draw_exergy_bars,
    draw_jedec_derating_chart, draw_line_profile_chart, draw_parametric_sweep_chart,
    draw_psychrometric_chart, draw_transient_curve, DiagramKind,
};
use crate::renderer3d::{
    pick_body_face_ex, pick_surface_point_ex, CameraViewPreset, FieldMode3D, FlowVizSettings,
    OrbitCamera, PickedBodyFace, PickedSurfacePoint, SliceAxis,
};
use crate::smart_controls::{PresetChip, SmartChange, SmartParam, SmartUsizeParam, UnitDomain};
use crate::ui_commercial::{
    cfd_state_text, draw_3d_commercial_toolbar_extras, draw_commercial_cae_tab,
    draw_picked_face_bc_bar, CommercialCaeState,
};
use crate::ui_guided::{
    capture_design_snapshot, draw_assistant_bar, draw_cad_import_wizard_modal,
    draw_categorized_material_combo, draw_design_compare_card, draw_help_button, draw_help_modal,
    draw_home_launcher_modal, draw_plain_language_diagnosis_card, AssistantMessage,
    CadImportWizardState, DesignSnapshot, HelpTopic,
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
    Airflow3d(Result<Box<Cfd3DSolution>, String>),
    AutoTune(Result<Box<AutoTuneOutcome>, String>),
    ClosedLoop(Result<Box<ClosedLoopOptResult>, String>),
}

/// Model files the app can open.
pub const CAD_EXTENSIONS: &[&str] = &[
    "kreate", "glb", "gltf", "3mf", "ply", "fbx", "step", "stp", "iges", "igs", "stl", "obj",
];

/// Background studies started by the user on top of the plain 3D solve.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StudyKind {
    MeshConvergence,
    DoeMatrix,
    RcNetwork,
    VvBenchmarks,
    Airflow3d,
}

/// Everything Undo / Redo has to restore together: the scene alone is not enough, because the
/// heatsink wizard and auto-tune rebuild geometry from the parameters next to it.
#[derive(Clone, Debug)]
pub struct SceneSnapshot {
    pub scene: ThermalScene3D,
    pub heatsink_params: HeatsinkParams,
    pub battery_spec: BatteryColdplateSpec,
    pub preset: ThermalPreset3D,
    pub from_preset: bool,
    pub target_temp_goal_c: f64,
}

impl SceneSnapshot {
    fn approx_bytes(&self) -> usize {
        self.scene
            .bodies
            .iter()
            .map(|b| {
                256 + 12 * (b.mesh.positions.len() + b.mesh.normals.len() + b.mesh.indices.len())
            })
            .sum()
    }
}

const UNDO_MAX_STEPS: usize = 25;
/// CAD assemblies can hold tens of megabytes of triangles, so history is bounded by size as well.
const UNDO_MAX_BYTES: usize = if cfg!(target_os = "android") {
    48 << 20
} else {
    256 << 20
};

/// Drops the oldest entries until the history fits, always keeping the latest step.
fn trim_history(stack: &mut Vec<SceneSnapshot>, max_steps: usize, max_bytes: usize) {
    let mut kept = 0usize;
    let mut bytes = 0usize;
    for snap in stack.iter().rev() {
        bytes += snap.approx_bytes();
        if kept > 0 && (kept >= max_steps || bytes > max_bytes) {
            break;
        }
        kept += 1;
    }
    stack.drain(..stack.len() - kept);
}

/// Identifies the inputs a solution was computed from.
fn scene_fingerprint(scene: &ThermalScene3D) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut h = std::collections::hash_map::DefaultHasher::new();
    let mut json = |v: Vec<u8>| v.hash(&mut h);
    let to_vec = |v: serde_json::Result<Vec<u8>>| v.unwrap_or_default();
    json(to_vec(serde_json::to_vec(&(
        scene.t_ambient_k,
        scene.h_conv_w_m2_k,
        scene.enable_radiation,
        scene.insulate_bottom,
        scene.grid_resolution,
        scene.transient_duration_s,
        scene.transient_dt_s,
        scene.initial_temperature_k,
        scene.default_contact_resistance_m2_k_w,
    ))));
    json(to_vec(serde_json::to_vec(&(
        &scene.contact_interfaces,
        &scene.face_bcs,
        &scene.cfd,
        &scene.probes,
        &scene.criteria,
    ))));
    for b in &scene.bodies {
        json(to_vec(serde_json::to_vec(&(
            &b.name,
            &b.material,
            &b.shape,
            b.heat_power_w,
            b.fixed_temperature_k,
            &b.custom_material,
            &b.load_profile,
        ))));
        json(bytemuck::cast_slice(&b.mesh.positions).to_vec());
        json(bytemuck::cast_slice(&b.mesh.indices).to_vec());
    }
    h.finish()
}

/// Predicted effect of each one-click remedy, filled in by a worker thread.
pub struct FixAdvice {
    scene_fp: u64,
    pub fixes: Vec<CoolingFix>,
    pub deltas: Vec<Option<Result<f64, String>>>,
    rx: Option<mpsc::Receiver<(usize, Result<f64, String>)>>,
    cancel: Arc<AtomicBool>,
}

impl Drop for FixAdvice {
    fn drop(&mut self) {
        self.cancel.store(true, Ordering::Relaxed);
    }
}

/// Background solve that follows a slider while it is being dragged.
struct LivePreview {
    rx: mpsc::Receiver<Option<Box<ThermalSolution3D>>>,
    cancel: Arc<AtomicBool>,
    outdated: bool,
}

impl Drop for LivePreview {
    fn drop(&mut self) {
        self.cancel.store(true, Ordering::Relaxed);
    }
}

struct JobHandle {
    progress: Arc<AtomicU8>,
    stage: Arc<Mutex<String>>,
    cancel: Arc<AtomicBool>,
}

struct JobSpec {
    is_solve: bool,
    scene_fp: u64,
    label: (&'static str, &'static str),
    stage: (&'static str, &'static str),
    start_pct: u8,
}

/// Whether a status message reports a problem, in either language.
fn is_warning_text(msg: &str) -> bool {
    const KO: [&str; 8] = [
        "경고",
        "주의",
        "오류",
        "실패",
        "위험",
        "초과",
        "없습니다",
        "않습니다",
    ];
    const EN: [&str; 9] = [
        "warning",
        "error",
        "failed",
        "cannot",
        "exceed",
        "danger",
        "caution",
        "not running",
        "no running",
    ];
    let lower = msg.to_lowercase();
    KO.iter().any(|w| msg.contains(w)) || EN.iter().any(|w| lower.contains(w))
}

/// The core solver reports its stage in Korean only; give the English UI an equivalent.
fn solver_stage_text(lang: Lang, pct: u8, msg: &str) -> String {
    if lang == Lang::Ko {
        return msg.to_string();
    }
    if let Some((_, step)) = msg.split_once("스텝 ") {
        return format!("Transient step {}", step.trim_end_matches('.'));
    }
    match pct {
        0..=9 => "Building the grid...",
        90..=99 => "Post-processing...",
        100 => "Done",
        _ => "Solving...",
    }
    .to_string()
}

/// True when `scene` still has the bodies `ThermalScene3D::from_heatsink(hp)` generates.
fn is_heatsink_built_from(scene: &ThermalScene3D, hp: &HeatsinkParams) -> bool {
    let built = ThermalScene3D::from_heatsink(hp);
    let same = |a: f32, b: f32| (a - b).abs() < 1e-6;
    built.bodies.len() == scene.bodies.len()
        && built.bodies.iter().zip(&scene.bodies).all(|(a, b)| {
            a.name == b.name
                && a.mesh.positions.len() == b.mesh.positions.len()
                && a.mesh
                    .positions
                    .iter()
                    .zip(&b.mesh.positions)
                    .all(|(p, q)| (0..3).all(|i| same(p[i], q[i])))
        })
}

pub struct ActiveAsyncJob {
    /// True for the plain 3D solve whose result replaces `solution_3d`.
    pub is_solve: bool,
    /// Fingerprint of the scene the job works on.
    pub scene_fp: u64,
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
    /// False once the scene comes from CAD, Kreate or a project instead of `active_preset_3d`.
    pub scene_from_preset: bool,
    pub heatsink_params: HeatsinkParams,
    pub battery_spec: BatteryColdplateSpec,
    pub cooling_preset: CoolingEnvironmentPreset,
    pub scene_3d: ThermalScene3D,
    pub solution_3d: Option<Arc<ThermalSolution3D>>,
    /// The scene changed but its solve failed or was stopped: `solution_3d` shows older inputs.
    pub solution_stale: bool,
    solution_fp: Option<u64>,
    fix_advice: Option<FixAdvice>,
    queued_study: Option<StudyKind>,
    pub mesh_dirty_gpu: bool,
    /// Only colours changed; the geometry on the GPU is still right.
    pub recolor_dirty_gpu: bool,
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
    pub transient_frame_idx: Option<usize>,
    pub transient_playing: bool,
    pub transient_play_speed: f32,
    pub transient_accum_s: f64,
    pub last_anim_instant: Option<Instant>,
    pub pending_html_report_path: Option<PathBuf>,

    // Async background solver & Undo/Redo history (v0.8.0)
    pub active_job: Option<ActiveAsyncJob>,
    pub undo_stack: Vec<SceneSnapshot>,
    pub redo_stack: Vec<SceneSnapshot>,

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
    doe_fp: u64,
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
    kreate_poll_rx: Option<mpsc::Receiver<Option<(KreateEndpoint, KreateSceneSnapshot)>>>,
    /// Kreate instance that wants the colours of the solve in progress.
    kreate_colors_for: Option<KreateEndpoint>,
    pub kreate_contact_tim_r_mm2: f64,
    // --- Kreate Remote / Mobile Collaborative Session (`kreate-collab` TCP 7878) ---
    pub kreate_collab_address: String,
    pub kreate_collab_room: String,
    pub kreate_collab_key: String,
    pub kreate_collab_auto_solve: bool,
    pub kreate_collab_link: Option<KreateSessionLink>,
    pub kreate_collab_status: String,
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

    // --- Adaptive White-Box UX, 2-Stage Live Drag Preview & 3D Direct Manipulation (v1.2.0) ---
    pub last_committed: SceneSnapshot,
    pub drag_undo_captured: bool,
    preview: Option<LivePreview>,
    pub is_preview_solution: bool,
    pub prev_t_max_c: Option<f64>,
    pub prev_r_theta_k_w: Option<f64>,
    pub prev_dp_pa: Option<f64>,
    pub target_temp_goal_c: f64,
    pub autotune_candidates: Vec<AutoTuneCandidate>,
    pub selected_body_3d: Option<PickedBodyFace>,

    // --- Commercial × Non-Expert Guided UX State ---
    pub home_launcher_open: bool,
    pub show_advanced_viewport_tools: bool,
    pub active_help_topic: Option<HelpTopic>,
    pub cad_import_wizard: Option<CadImportWizardState>,
    pub design_snapshots: Vec<DesignSnapshot>,
    pub assistant_open: bool,
    pub assistant_input: String,
    pub assistant_history: Vec<AssistantMessage>,
    pub hvac_room_area_m2: f64,
    pub hvac_target_c: f64,
    pub hvac_show_advanced: bool,
    pub last_exported_path: Option<PathBuf>,
    pub autosave_enabled: bool,
    pub has_autosave: bool,
    pub last_autosave_at: Option<Instant>,
    autosave_dirty: bool,
    autosave_worker: Option<std::thread::JoinHandle<bool>>,
    pub recent_projects: Vec<RecentProjectEntry>,
}

impl Default for AppState {
    fn default() -> Self {
        let heatsink_params = HeatsinkParams::default();
        let battery_spec = BatteryColdplateSpec::default();
        let scene_3d = ThermalScene3D::from_heatsink(&heatsink_params);
        let last_committed = SceneSnapshot {
            scene: scene_3d.clone(),
            heatsink_params: heatsink_params.clone(),
            battery_spec: battery_spec.clone(),
            preset: ThermalPreset3D::CpuFinnedHeatsink,
            from_preset: true,
            target_temp_goal_c: 75.0,
        };
        let hidden_bodies = vec![false; scene_3d.bodies.len()];
        let solution_3d = solve_thermal_3d(&scene_3d).ok().map(Arc::new);
        let solution_fp = solution_3d.is_some().then(|| scene_fingerprint(&scene_3d));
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
            lang: Lang::Ko,
            ux_level: UxLevel::Beginner,
            tab: WorkspaceTab::Thermal3D,
            sidebar_3d_tab: Sidebar3DTab::Geometry,
            ui_scale: 1.0,
            mobile_drawer_open: false,
            mobile_sheet_snap: MobileSheetSnap::Collapsed,
            mobile_menu_open: false,
            mobile_touch_tool: MobileTouchTool::Orbit,
            mobile_ui_preview: false,
            active_preset_3d: ThermalPreset3D::CpuFinnedHeatsink,
            scene_from_preset: true,
            heatsink_params,
            battery_spec,
            cooling_preset: CoolingEnvironmentPreset::StandardCoolingFan,
            scene_3d,
            solution_3d,
            solution_stale: false,
            solution_fp,
            fix_advice: None,
            queued_study: None,
            mesh_dirty_gpu: true,
            recolor_dirty_gpu: false,
            camera,
            colormap: ColormapKind::Ironbow,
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
            transient_playing: false,
            transient_play_speed: 1.0,
            transient_accum_s: 0.0,
            last_anim_instant: None,
            pending_html_report_path: None,
            active_job: None,
            undo_stack: Vec::new(),
            redo_stack: Vec::new(),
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
            doe_fp: 0,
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
            kreate_poll_rx: None,
            kreate_colors_for: None,
            kreate_contact_tim_r_mm2: 25.0,
            kreate_collab_address: format!("127.0.0.1:{KREATE_COLLAB_DEFAULT_PORT}"),
            kreate_collab_room: "main".to_string(),
            kreate_collab_key: String::new(),
            kreate_collab_auto_solve: true,
            kreate_collab_link: None,
            kreate_collab_status: String::new(),
            local_bridge_port: None,
            status_toast: ready_text(Lang::Ko).into(),
            update_settings: load_settings(),
            update_modal_open: false,
            update_status: UpdateUiStatus::Idle,
            update_check_result: None,
            update_apply_report: None,
            update_progress: None,
            update_rx: None,
            restart_requested: false,
            last_committed,
            drag_undo_captured: false,
            preview: None,
            is_preview_solution: false,
            prev_t_max_c: None,
            prev_r_theta_k_w: None,
            prev_dp_pa: None,
            target_temp_goal_c: 75.0,
            autotune_candidates: Vec::new(),
            selected_body_3d: None,
            home_launcher_open: false,
            show_advanced_viewport_tools: false,
            active_help_topic: None,
            cad_import_wizard: None,
            design_snapshots: Vec::new(),
            assistant_open: false,
            assistant_input: String::new(),
            assistant_history: Vec::new(),
            hvac_room_area_m2: 33.0,
            hvac_target_c: 24.0,
            hvac_show_advanced: false,
            last_exported_path: None,
            autosave_enabled: false,
            has_autosave: false,
            last_autosave_at: None,
            autosave_dirty: false,
            autosave_worker: None,
            recent_projects: Vec::new(),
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
        self.push_undo_snapshot();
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
        // Projects do not record which preset they started from; only the parametric heatsink
        // matters, because its wizard regenerates the geometry from `heatsink_params`.
        let preset = is_heatsink_built_from(&proj.scene_3d, &self.heatsink_params)
            .then_some(ThermalPreset3D::CpuFinnedHeatsink);
        self.install_scene(proj.scene_3d, preset);
        self.run_cycle_solver();
        self.start_3d_solver_async();
    }

    /// Restores the crash-recovery slot; a damaged file is reported instead of being ignored.
    pub fn restore_autosave(&mut self) -> bool {
        match load_autosave() {
            Some(proj) => {
                self.load_from_project(proj);
                self.has_autosave = false;
                self.status_toast = self
                    .lang
                    .pick(
                        "자동저장 작업을 복원했습니다.",
                        "Restored autosaved session.",
                    )
                    .into();
                true
            }
            None => {
                self.has_autosave = false;
                self.status_toast = format!(
                    "{}: {}",
                    self.lang.pick(
                        "자동저장 파일이 손상되어 복원할 수 없습니다",
                        "The autosave file is damaged and cannot be restored",
                    ),
                    autosave_path().display()
                );
                false
            }
        }
    }

    pub fn load_mesh_file(&mut self, path: &std::path::Path) {
        let title = path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("ImportedCAD")
            .to_string();
        let (bodies, toast) = if is_kreate_native_extension(path) {
            match load_kreate_or_cad_file(
                path,
                SolidMaterialId::Aluminum6063,
                &self.kreate_assignments,
            ) {
                Ok(bodies) => {
                    let ext = path
                        .extension()
                        .and_then(|s| s.to_str())
                        .unwrap_or("kreate")
                        .to_ascii_uppercase();
                    let count = bodies.len();
                    let toast = match self.lang {
                        Lang::Ko => format!(
                            "Kreate 네이티브({ext}) 불러오기 완료 ({count}개 부품 · 열해석 시작)"
                        ),
                        Lang::En => {
                            format!("Loaded native Kreate {ext} ({count} bodies · solving)")
                        }
                    };
                    (bodies, toast)
                }
                Err(e) => {
                    self.status_toast = e;
                    return;
                }
            }
        } else {
            match import_cad_assembly_with_unit(path, self.cad_import_unit) {
                Ok(asm) => {
                    let solid_count = asm.solids.len();
                    let mut bodies: Vec<BodyPart> = asm
                        .solids
                        .into_iter()
                        .map(|s| {
                            let low = s.name.to_ascii_lowercase();
                            let is_source = ["die", "cpu", "chip", "cell"]
                                .iter()
                                .any(|k| low.contains(k));
                            BodyPart {
                                material: infer_material_from_name(&s.name)
                                    .unwrap_or(SolidMaterialId::Aluminum6063),
                                name: s.name,
                                mesh: s.mesh,
                                shape: VolumeShape::CustomMesh,
                                heat_power_w: if is_source { 45.0 } else { 0.0 },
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
                    let toast = match self.lang {
                        Lang::Ko => format!(
                            "{} 불러오기 완료 ({}개 솔리드 | 단위: {}, ×{:.4}, 원본 최대 {:.1} | 발열원당 45 W 가정)",
                            asm.format.label(),
                            solid_count,
                            asm.applied_unit.label_ko(),
                            asm.scale_factor,
                            asm.raw_max_dim
                        ),
                        Lang::En => format!(
                            "Loaded {} ({} solids | unit: {}, ×{:.4}, raw max {:.1} | assuming 45 W per heat source)",
                            asm.format.label(),
                            solid_count,
                            asm.applied_unit.label_en(),
                            asm.scale_factor,
                            asm.raw_max_dim
                        ),
                    };
                    (bodies, toast)
                }
                Err(e) => {
                    self.status_toast = format!("{e}");
                    return;
                }
            }
        };
        let mut scene = ThermalScene3D {
            title,
            bodies,
            ..ThermalScene3D::default()
        };
        let (mn, mx) = scene.bounds();
        scene.probes = vec![ThermalProbe {
            name: "TC1_Center".into(),
            pos_m: [
                0.5 * (mn[0] + mx[0]),
                0.5 * (mn[1] + mx[1]),
                0.5 * (mn[2] + mx[2]),
            ],
        }];
        self.replace_scene(scene, None);
        self.start_3d_solver_async();
        self.tab = WorkspaceTab::Thermal3D;
        if self.ux_level == UxLevel::Beginner {
            self.cad_import_wizard = Some(CadImportWizardState::from_scene(&self.scene_3d));
        }
        self.status_toast = toast;
    }

    /// Switches the active 3D preset, fits camera bounds, resets target temp goal, and solves asynchronously.
    pub fn select_3d_preset(&mut self, p: ThermalPreset3D) {
        let scene = if p == ThermalPreset3D::CpuFinnedHeatsink {
            ThermalScene3D::from_heatsink(&self.heatsink_params)
        } else {
            ThermalScene3D::from_preset(p)
        };
        self.replace_scene(scene, Some(p));
        self.target_temp_goal_c = p.default_target_temp_c();
        self.start_3d_solver_async();
    }

    /// True while the scene is the parametric heatsink, i.e. while regenerating it from
    /// `heatsink_params` cannot destroy a model the user brought in.
    pub fn is_parametric_heatsink(&self) -> bool {
        self.scene_from_preset && self.active_preset_3d == ThermalPreset3D::CpuFinnedHeatsink
    }

    /// Replaces the model with a different one (undoable) and forgets what was computed for the
    /// old one. The caller starts the solve.
    pub fn replace_scene(&mut self, scene: ThermalScene3D, preset: Option<ThermalPreset3D>) {
        self.push_undo_snapshot();
        self.install_scene(scene, preset);
    }

    fn install_scene(&mut self, scene: ThermalScene3D, preset: Option<ThermalPreset3D>) {
        self.stop_active_job();
        if let Some(p) = preset {
            self.active_preset_3d = p;
        }
        self.scene_from_preset = preset.is_some();
        self.scene_3d = scene;
        self.cooling_preset = CoolingEnvironmentPreset::from_h(self.scene_3d.h_conv_w_m2_k);
        self.forget_model_state();
        let (mn, mx) = self.scene_3d.bounds();
        self.camera.fit_bounds(mn, mx);
        self.commit_scene();
    }

    /// Watts of the heat load that the grid failed to resolve, as `(expected, resolved)`.
    pub fn unresolved_heat_w(&self) -> Option<(f64, f64)> {
        if self.is_preview_solution || self.solution_stale || self.active_job.is_some() {
            return None;
        }
        let sol = self.solution_3d.as_ref()?;
        lost_heat_w(&self.scene_3d, sol)
    }

    /// Why the numbers on screen must not be read as the answer for the current inputs:
    /// `(chip, explanation)`. A verdict badge is not shown next to it.
    pub fn solution_warning(&self) -> Option<(String, String)> {
        let lang = self.lang;
        if self.solution_stale {
            return Some((
                lang.pick("⚠ 변경 전 조건", "⚠ Previous inputs").into(),
                lang.pick(
                    "마지막 변경의 해석이 끝나지 않아 이전 조건의 결과를 보여주고 있습니다. [▶ 해석]을 다시 누르세요.",
                    "The solve for the last change did not finish, so these results belong to the previous inputs. Press Solve again.",
                )
                .into(),
            ));
        }
        let (want, got) = self.unresolved_heat_w()?;
        Some((
            lang.pick("⚠ 격자 부족", "⚠ Grid too coarse").into(),
            match lang {
                Lang::Ko => format!(
                    "발열 {want:.1} W 중 {got:.1} W만 격자에 반영되어 온도가 실제보다 낮게 나옵니다. FVM 격자 해상도를 높이세요."
                ),
                Lang::En => format!(
                    "Only {got:.1} of {want:.1} W reached the grid, so temperatures are too low. Increase the FVM grid resolution."
                ),
            },
        ))
    }

    /// Switches Korean/English. The status line is a finished sentence, so it is written anew.
    pub fn switch_language(&mut self) {
        self.lang = match self.lang {
            Lang::Ko => Lang::En,
            Lang::En => Lang::Ko,
        };
        self.status_toast = match self.solution_3d {
            Some(ref sol) if !self.solution_stale && !self.is_preview_solution => {
                diagnosis(self.lang, sol)
            }
            _ => ready_text(self.lang).into(),
        };
    }

    /// The solution if it belongs to the inputs on screen; otherwise tells the user why reports,
    /// exports and follow-up analyses have to wait.
    pub fn current_solution(&mut self) -> Option<Arc<ThermalSolution3D>> {
        let lang = self.lang;
        let solving = self.active_job.as_ref().is_some_and(|j| j.is_solve);
        let reason = if solving {
            lang.pick(
                "3D 해석이 진행 중입니다 — 끝난 뒤 다시 시도해 주세요",
                "Cannot continue yet — the 3D solve is still running",
            )
        } else if self.solution_3d.is_none() {
            lang.pick(
                "3D 해석 결과가 없습니다 — 먼저 [▶ 해석]을 실행하세요",
                "Cannot continue without a 3D result — press Solve first",
            )
        } else if self.solution_stale
            || self.is_preview_solution
            || self.solution_fp != Some(scene_fingerprint(&self.scene_3d))
        {
            lang.pick(
                "입력이 바뀌어 화면의 결과와 맞지 않습니다 — [▶ 해석]을 다시 실행하세요",
                "Cannot continue: the inputs changed since the last result — press Solve again",
            )
        } else {
            return self.solution_3d.clone();
        };
        self.status_toast = reason.into();
        None
    }

    /// Drops every result and selection that belongs to the previous model.
    fn forget_model_state(&mut self) {
        self.preview = None;
        self.hidden_bodies = vec![false; self.scene_3d.bodies.len()];
        self.solution_3d = None;
        self.solution_fp = None;
        self.solution_stale = false;
        self.is_preview_solution = false;
        self.transient_frame_idx = None;
        self.transient_playing = false;
        self.cached_display_mesh = None;
        self.prev_t_max_c = None;
        self.prev_r_theta_k_w = None;
        self.prev_dp_pa = None;
        self.autotune_candidates.clear();
        self.doe_result = None;
        self.fan_op = None;
        self.queued_study = None;
        self.selected_body_3d = None;
        self.cae.picked_face = None;
        self.cae.topo_preview_active = false;
        self.new_bc_body_idx = 0;
        self.forget_derived_results();
        self.mesh_dirty_gpu = true;
    }

    /// Drops analyses derived from one particular solution once the inputs differ.
    fn forget_derived_results(&mut self) {
        self.convergence_study = None;
        self.rc_network = None;
        self.fix_advice = None;
        self.hover_point = None;
        self.picked_point = None;
        self.cae.ab_diff = None;
        self.cae.cut_plane_2d = None;
        self.cae.flir_result = None;
        self.cae.cfd3d_result = None;
        self.cae.s2s_result = None;
        self.cae.delphi_ctm = None;
        self.cae.uq_result = None;
        self.cae.stretched_grid_info = None;
    }

    /// Writes the crash-recovery slot on a worker thread, at most once per 15 s.
    ///
    /// Returns the time until the next write is due, or `None` when nothing is waiting. While a
    /// previous session can still be restored its file is left alone.
    pub fn tick_autosave(&mut self) -> Option<std::time::Duration> {
        const INTERVAL: std::time::Duration = std::time::Duration::from_secs(15);
        if !self.autosave_pending() {
            return None;
        }
        if let Some(t) = self.last_autosave_at {
            let left = INTERVAL.saturating_sub(t.elapsed());
            if !left.is_zero() {
                return Some(left);
            }
        }
        if self
            .autosave_worker
            .as_ref()
            .is_some_and(|w| !w.is_finished())
        {
            return Some(std::time::Duration::from_secs(1));
        }
        self.autosave_dirty = false;
        self.last_autosave_at = Some(Instant::now());
        let project = self.to_project();
        self.autosave_worker = Some(std::thread::spawn(move || write_autosave(&project).is_ok()));
        None
    }

    fn autosave_pending(&self) -> bool {
        let previous_session_on_offer = self.has_autosave && self.undo_stack.is_empty();
        self.autosave_enabled && self.autosave_dirty && !previous_session_on_offer
    }

    /// Writes unsaved changes immediately; called before the process may end.
    pub fn flush_autosave(&mut self) {
        if let Some(w) = self.autosave_worker.take() {
            let _ = w.join();
        }
        if self.autosave_pending() && write_autosave(&self.to_project()).is_ok() {
            self.autosave_dirty = false;
        }
    }

    pub fn recompute_psychrometrics(&mut self) {
        self.autosave_dirty = true;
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
        let speed = self.flow_style.speed.clamp(0.25, 2.50);
        self.flow_anim_time = (self.flow_anim_time + dt * speed) % 1000.0;
        true
    }

    pub fn tick_transient_animation(&mut self) -> bool {
        if !self.transient_playing {
            self.last_anim_instant = None;
            return false;
        }
        let n_frames = self
            .solution_3d
            .as_ref()
            .map(|s| s.transient_frames.len())
            .unwrap_or(0);
        if n_frames < 2 {
            self.transient_playing = false;
            self.last_anim_instant = None;
            return false;
        }
        let now = Instant::now();
        let dt = self
            .last_anim_instant
            .map(|prev| now.duration_since(prev).as_secs_f64().min(0.25))
            .unwrap_or(0.0);
        self.last_anim_instant = Some(now);
        self.transient_accum_s += dt * self.transient_play_speed as f64;
        // Advance ~5 frames per second at 1x speed
        let step_interval = 0.20;
        if self.transient_accum_s >= step_interval {
            let steps = (self.transient_accum_s / step_interval).floor() as usize;
            self.transient_accum_s -= steps as f64 * step_interval;
            let cur = self.transient_frame_idx.unwrap_or(0);
            let next = (cur + steps) % n_frames;
            self.transient_frame_idx = Some(next);
            self.recolor_dirty_gpu = true;
        }
        true
    }

    pub fn sync_hidden_bodies_len(&mut self) {
        self.hidden_bodies.resize(self.scene_3d.bodies.len(), false);
    }

    pub(crate) fn scene_snapshot(&self) -> SceneSnapshot {
        SceneSnapshot {
            scene: self.scene_3d.clone(),
            heatsink_params: self.heatsink_params.clone(),
            battery_spec: self.battery_spec.clone(),
            preset: self.active_preset_3d,
            from_preset: self.scene_from_preset,
            target_temp_goal_c: self.target_temp_goal_c,
        }
    }

    /// Remembers the current scene as the state the next Undo step returns to.
    pub fn commit_scene(&mut self) {
        self.last_committed = self.scene_snapshot();
        self.autosave_dirty = true;
    }

    fn push_history(&mut self, snap: SceneSnapshot) {
        self.capture_delta_reference();
        self.undo_stack.push(snap);
        trim_history(&mut self.undo_stack, UNDO_MAX_STEPS, UNDO_MAX_BYTES);
        self.redo_stack.clear();
    }

    /// Records the current scene; call this *before* changing it.
    pub fn push_undo_snapshot(&mut self) {
        let snap = self.scene_snapshot();
        self.push_history(snap);
    }

    /// Records the last committed scene; for widgets that have already changed `scene_3d`.
    pub fn push_undo_before_edit(&mut self) {
        let snap = self.last_committed.clone();
        self.push_history(snap);
    }

    pub(crate) fn restore_snapshot(&mut self, snap: SceneSnapshot) {
        let other_model = snap.preset != self.active_preset_3d
            || snap.from_preset != self.scene_from_preset
            || snap.scene.title != self.scene_3d.title;
        self.stop_active_job();
        self.scene_3d = snap.scene;
        self.heatsink_params = snap.heatsink_params;
        self.battery_spec = snap.battery_spec;
        self.active_preset_3d = snap.preset;
        self.scene_from_preset = snap.from_preset;
        self.target_temp_goal_c = snap.target_temp_goal_c;
        self.drag_undo_captured = false;
        self.selected_body_3d = None;
        if other_model {
            self.forget_model_state();
            let (mn, mx) = self.scene_3d.bounds();
            self.camera.fit_bounds(mn, mx);
        }
        self.sync_hidden_bodies_len();
        self.start_3d_solver_async();
    }

    pub fn undo_3d(&mut self) {
        if let Some(prev) = self.undo_stack.pop() {
            self.capture_delta_reference();
            self.redo_stack.push(self.scene_snapshot());
            trim_history(&mut self.redo_stack, UNDO_MAX_STEPS, UNDO_MAX_BYTES);
            self.restore_snapshot(prev);
            self.status_toast = self
                .lang
                .pick("실행 취소(Undo) 적용", "Undid last 3D scene change")
                .into();
        }
    }

    pub fn redo_3d(&mut self) {
        if let Some(next) = self.redo_stack.pop() {
            self.capture_delta_reference();
            self.undo_stack.push(self.scene_snapshot());
            trim_history(&mut self.undo_stack, UNDO_MAX_STEPS, UNDO_MAX_BYTES);
            self.restore_snapshot(next);
            self.status_toast = self
                .lang
                .pick("다시 실행(Redo) 적용", "Redid 3D scene change")
                .into();
        }
    }

    /// Captures the current full-precision 3D solution metrics as the automatic Before/After `Δ` reference.
    pub fn capture_delta_reference(&mut self) {
        if self.is_preview_solution {
            return;
        }
        if let Some(ref sol) = self.solution_3d {
            self.prev_t_max_c = Some(sol.t_max_k - 273.15);
            self.prev_r_theta_k_w = sol.r_theta_ja_k_w;
            self.prev_dp_pa = sol.cfd_result.as_ref().map(|c| c.pressure_drop_pa);
        }
    }

    /// Returns `(delta_t_max_c, is_pinned_baseline)` comparing current `Tmax` against Baseline A (if pinned)
    /// or the previous committed solve (`prev_t_max_c`). Negative `delta_t_max_c` means cooling improved!
    pub fn active_delta_t_c(&self) -> Option<(f64, bool)> {
        let cur_c = self.solution_3d.as_ref().map(|s| s.t_max_k - 273.15)?;
        if let Some(ref base) = self.cae.baseline_solution {
            let d = cur_c - (base.t_max_k - 273.15);
            if d.abs() >= 0.05 {
                return Some((d, true));
            }
        }
        if let Some(prev_c) = self.prev_t_max_c {
            let d = cur_c - prev_c;
            if d.abs() >= 0.05 {
                return Some((d, false));
            }
        }
        None
    }

    /// Pins the current 3D solution as Baseline A for ongoing `ΔT` comparison.
    pub fn pin_current_as_baseline(&mut self) {
        if let Some(ref sol) = self.solution_3d {
            let tc = sol.t_max_k - 273.15;
            self.cae.baseline_solution = Some(sol.clone());
            self.cae.baseline_label = format!("Base A ({tc:.1}°C)");
            self.cae.ab_diff = None;
            self.prev_t_max_c = Some(tc);
            self.status_toast = self
                .lang
                .pick(
                    "현재 상태를 기준안(📌 Base A)으로 고정했습니다 — 값을 조절하면 실시간 ΔT 개선량이 표시됩니다!",
                    "Pinned current state as Baseline A — adjust parameters to see live ΔT improvement!",
                )
                .into();
        }
    }

    /// Solves the scene being dragged on a worker thread and shows it as a preview.
    ///
    /// One preview runs at a time; changes made meanwhile are picked up by the next one, so the
    /// UI thread never waits for the solver and the newest slider position always wins.
    pub fn run_3d_fast_preview(&mut self) {
        self.stop_active_job();
        if let Some(ref mut p) = self.preview {
            p.outdated = true;
            return;
        }
        let scene = quick_scene(&self.scene_3d);
        let cancel = Arc::new(AtomicBool::new(false));
        let (tx, rx) = mpsc::channel();
        let stop = Arc::clone(&cancel);
        std::thread::spawn(move || {
            let sol = solve_thermal_3d_with_progress(&scene, Some(&stop), &|_, _| {}).ok();
            let sol = sol.filter(|s| lost_heat_w(&scene, s).is_none());
            let _ = tx.send(sol.map(Box::new));
        });
        self.preview = Some(LivePreview {
            rx,
            cancel,
            outdated: false,
        });
    }

    pub fn preview_running(&self) -> bool {
        self.preview.is_some()
    }

    pub fn fix_advice_running(&self) -> bool {
        self.fix_advice.as_ref().is_some_and(|a| a.rx.is_some())
    }

    /// Everything has to be uploaded again because the GPU device is new.
    pub fn mark_gpu_dirty(&mut self) {
        self.mesh_dirty_gpu = true;
        self.cae.iso_dirty_gpu = self.cae.show_isosurface;
        self.cae.cfd3d_dirty_gpu = self.cae.cfd3d_result.is_some();
    }

    /// Shows a finished preview and starts the next one if the slider moved on. Returns `true`
    /// while a preview is running.
    pub fn poll_preview(&mut self) -> bool {
        let Some(ref p) = self.preview else {
            return false;
        };
        let sol = match p.rx.try_recv() {
            Ok(sol) => sol,
            Err(mpsc::TryRecvError::Empty) => return true,
            Err(mpsc::TryRecvError::Disconnected) => None,
        };
        let outdated = p.outdated;
        self.preview = None;
        if let Some(sol) = sol {
            if !self.lock_color_range {
                self.manual_color_min = (sol.t_min_k - 273.15) as f32;
                self.manual_color_max = (sol.t_max_k - 273.15) as f32;
            }
            self.transient_frame_idx = None;
            self.transient_playing = false;
            self.solution_3d = Some(Arc::from(sol));
            self.is_preview_solution = true;
            self.mesh_dirty_gpu = true;
        }
        if outdated {
            self.run_3d_fast_preview();
        }
        self.preview.is_some()
    }

    /// Unified 2-stage handler for [`SmartChange`]:
    /// - Captures a single coalesced Undo snapshot (`last_committed`) on drag start
    /// - Updates 3D heatmap live while dragging (`preview_changed`)
    /// - Launches full-precision background 3D FVM+CFD+Transient solve on release/button (`committed`).
    pub fn apply_3d_smart_change(&mut self, ch: SmartChange) {
        if !ch.any() {
            return;
        }
        if !self.drag_undo_captured {
            self.push_undo_before_edit();
            self.drag_undo_captured = true;
        }
        if ch.committed {
            self.drag_undo_captured = false;
            self.cooling_preset = CoolingEnvironmentPreset::from_h(self.scene_3d.h_conv_w_m2_k);
            self.start_3d_solver_async();
        } else if ch.preview_changed {
            self.run_3d_fast_preview();
        }
    }

    /// Goal-Driven Reverse Thermal Design ("몇 도 이하로 낮추고 싶으신가요?"):
    /// searches three alternatives on a worker thread, each verified by a coarse 3D solve.
    pub fn run_goal_driven_autotune(&mut self) {
        if self.cae.baseline_solution.is_none() {
            self.pin_current_as_baseline();
        }
        self.autotune_candidates.clear();
        self.commit_scene();
        let req = AutoTuneRequest {
            scene: self.scene_3d.clone(),
            heatsink: self
                .is_parametric_heatsink()
                .then(|| self.heatsink_params.clone()),
            pareto_cfg: self.cae.pareto_cfg.clone(),
            goal_c: self.target_temp_goal_c,
        };
        let fp = scene_fingerprint(&req.scene);
        self.spawn_job(
            JobSpec {
                is_solve: false,
                scene_fp: fp,
                label: ("목표 온도 역설계 중", "Auto-Tuning to Goal"),
                stage: (
                    "후보 설계를 실제 해석으로 비교하는 중...",
                    "Comparing candidate designs by solving them...",
                ),
                start_pct: 1,
            },
            move |job| {
                let res = propose_designs(&req, &job.cancel, &|pct| {
                    job.progress.store(pct, Ordering::Relaxed)
                });
                AsyncJobOutput::AutoTune(res.map(Box::new))
            },
        );
    }

    fn finish_autotune(&mut self, out: AutoTuneOutcome) {
        if let Some((cfg, res)) = out.pareto {
            self.cae.pareto_cfg = cfg;
            self.cae.pareto_result = Some(res);
        }
        let best = out
            .candidates
            .iter()
            .find(|c| c.meets_goal)
            .or_else(|| {
                out.candidates
                    .iter()
                    .min_by(|a, b| a.t_max_c.total_cmp(&b.t_max_c))
            })
            .cloned();
        self.autotune_candidates = out.candidates;
        if let Some(c) = best {
            let met = c.meets_goal;
            self.apply_autotune_candidate(c);
            self.status_toast = if met {
                self.lang
                    .pick(
                        "목표 온도를 만족하는 설계를 적용했습니다 — 정밀 해석 중",
                        "Applied a design that meets the goal — running the full solve",
                    )
                    .into()
            } else {
                self.lang
                    .pick(
                        "목표에 도달하는 안이 없어 가장 낮은 온도의 안을 적용했습니다",
                        "No candidate reaches the goal; applied the coolest one",
                    )
                    .into()
            };
        }
    }

    /// Searches the lightest heatsink that meets the goal with full 3D solves on a worker thread.
    pub fn start_closed_loop_async(&mut self) {
        self.commit_scene();
        let mut hp = self.heatsink_params.clone();
        // The search builds its own scenes from the parameters, so they have to carry the
        // conditions the user set on the scene.
        hp.t_ambient_k = self.scene_3d.t_ambient_k;
        let load: f64 = self.scene_3d.bodies.iter().map(|b| b.heat_power_w).sum();
        if load > 0.0 {
            hp.heat_load_w = load;
        }
        let goal_k = self.target_temp_goal_c + 273.15;
        let cfd = self.scene_3d.cfd.enabled;
        let fp = scene_fingerprint(&self.scene_3d);
        self.spawn_job(
            JobSpec {
                is_solve: false,
                scene_fp: fp,
                label: ("3D 폐루프 최적화 중", "3D Closed-Loop Optimisation"),
                stage: (
                    "핀 개수·높이 조합을 3D로 해석하는 중...",
                    "Solving fin count / height combinations in 3D...",
                ),
                start_pct: 10,
            },
            move |_| {
                AsyncJobOutput::ClosedLoop(
                    closed_loop_heatsink_optimize(&hp, goal_k, None, cfd)
                        .map(Box::new)
                        .map_err(|e| e.to_string()),
                )
            },
        );
    }

    fn finish_closed_loop(&mut self, opt: ClosedLoopOptResult) {
        let hp = opt.best_params;
        let mut scene = rebuild_heatsink_scene(&self.scene_3d, &hp);
        scene.h_conv_w_m2_k = opt.best_scene.h_conv_w_m2_k;
        scene.cfd = opt.best_scene.cfd;
        let toast = format!(
            "{} ({}×): {}={}, H={:.0} mm — {}",
            self.lang
                .pick("3D 폐루프 최적화 완료", "3D closed-loop search done"),
            opt.iterations.len(),
            self.lang.pick("핀", "fins"),
            hp.fin_count,
            hp.fin_height_m * 1e3,
            if opt.target_met {
                self.lang.pick("목표 달성", "goal met")
            } else {
                self.lang.pick("목표 미달", "goal not met")
            }
        );
        self.apply_autotune_candidate(AutoTuneCandidate {
            badge_ko: String::new(),
            badge_en: String::new(),
            summary_ko: String::new(),
            summary_en: String::new(),
            t_max_c: opt.best_solution.t_max_k - 273.15,
            meets_goal: opt.target_met,
            scene,
            heatsink_override: Some(hp),
        });
        self.status_toast = toast;
    }

    /// Makes one auto-tune candidate the current design (undoable) and solves it.
    pub fn apply_autotune_candidate(&mut self, c: AutoTuneCandidate) {
        self.push_undo_snapshot();
        if let Some(hp) = c.heatsink_override {
            self.heatsink_params = hp.clone();
            std::thread::spawn(move || {
                if let Some(ep) = discover_kreate() {
                    let _ = push_heatsink_to_kreate(&ep, &hp);
                }
            });
        }
        self.scene_3d = c.scene;
        self.cooling_preset = CoolingEnvironmentPreset::from_h(self.scene_3d.h_conv_w_m2_k);
        self.sync_hidden_bodies_len();
        self.selected_body_3d = None;
        let (mn, mx) = self.scene_3d.bounds();
        self.camera.fit_bounds(mn, mx);
        self.start_3d_solver_async();
    }

    /// Applies one remedy from the overheat card (undoable) and solves it.
    pub fn apply_cooling_fix(&mut self, fix: CoolingFix) {
        self.push_undo_snapshot();
        let parametric = self.is_parametric_heatsink();
        fix.apply(
            &mut self.scene_3d,
            parametric.then_some(&mut self.heatsink_params),
        );
        self.cooling_preset = CoolingEnvironmentPreset::from_h(self.scene_3d.h_conv_w_m2_k);
        self.sync_hidden_bodies_len();
        self.selected_body_3d = None;
        if matches!(fix, CoolingFix::BiggerFins { .. }) {
            let (mn, mx) = self.scene_3d.bounds();
            self.camera.fit_bounds(mn, mx);
        }
        self.start_3d_solver_async();
    }

    /// Remedies for the current scene with the temperature change a coarse solve predicts for
    /// each (`None` while that solve is still running).
    pub fn cooling_fix_advice(&mut self) -> Vec<(CoolingFix, Option<Result<f64, String>>)> {
        let hp = self
            .is_parametric_heatsink()
            .then(|| self.heatsink_params.clone());
        let settled = !self.is_preview_solution && self.active_job.is_none();
        let fp = match self.solution_fp {
            Some(fp) if settled && !self.solution_stale => fp,
            _ => {
                return CoolingFix::applicable(&self.scene_3d, hp.as_ref())
                    .into_iter()
                    .map(|f| (f, None))
                    .collect();
            }
        };
        if self.fix_advice.as_ref().is_none_or(|a| a.scene_fp != fp) {
            let fixes = CoolingFix::applicable(&self.scene_3d, hp.as_ref());
            let cancel = Arc::new(AtomicBool::new(false));
            let (tx, rx) = mpsc::channel();
            let (scene, todo, stop) = (self.scene_3d.clone(), fixes.clone(), cancel.clone());
            std::thread::spawn(move || {
                let base = steady_peak_c(&scene, &stop);
                for (i, fix) in todo.into_iter().enumerate() {
                    let d = base
                        .clone()
                        .and_then(|b| fix.estimate_delta_c(&scene, hp.as_ref(), b, &stop));
                    if tx.send((i, d)).is_err() {
                        return;
                    }
                }
            });
            self.fix_advice = Some(FixAdvice {
                scene_fp: fp,
                deltas: vec![None; fixes.len()],
                fixes,
                rx: Some(rx),
                cancel,
            });
        }
        self.poll_fix_advice();
        let adv = self.fix_advice.as_ref().expect("just created");
        adv.fixes
            .iter()
            .copied()
            .zip(adv.deltas.iter().cloned())
            .collect()
    }

    /// Collects finished remedy estimates; returns `true` while more are coming.
    pub fn poll_fix_advice(&mut self) -> bool {
        let Some(ref mut adv) = self.fix_advice else {
            return false;
        };
        let Some(ref rx) = adv.rx else {
            return false;
        };
        loop {
            match rx.try_recv() {
                Ok((i, d)) => adv.deltas[i] = Some(d),
                Err(mpsc::TryRecvError::Empty) => return true,
                Err(mpsc::TryRecvError::Disconnected) => {
                    for d in &mut adv.deltas {
                        d.get_or_insert_with(|| Err("worker stopped".into()));
                    }
                    adv.rx = None;
                    return false;
                }
            }
        }
    }

    /// Abandons the running job; its result can no longer reach the UI.
    fn stop_active_job(&mut self) {
        if let Some(job) = self.active_job.take() {
            job.cancel_flag.store(true, Ordering::Relaxed);
        }
    }

    pub fn cancel_active_job(&mut self) {
        let Some(job) = self.active_job.take() else {
            return;
        };
        job.cancel_flag.store(true, Ordering::Relaxed);
        self.queued_study = None;
        if job.is_solve && self.solution_fp != Some(job.scene_fp) {
            self.solution_stale = self.solution_3d.is_some();
            self.status_toast = self
                .lang
                .pick(
                    "해석을 중단했습니다 — 표시된 결과는 변경 전 조건입니다",
                    "Solve cancelled — the results shown are for the previous inputs",
                )
                .into();
        } else {
            self.status_toast = self
                .lang
                .pick("작업을 중단했습니다", "Job cancelled")
                .into();
        }
    }

    fn apply_3d_solution(&mut self, sol: ThermalSolution3D, scene_fp: u64) {
        if self.solution_fp != Some(scene_fp) {
            self.forget_derived_results();
        }
        if sol.transient_frames.len() >= 2 {
            self.transient_frame_idx = Some(sol.transient_frames.len() - 1);
        } else {
            self.transient_frame_idx = None;
            self.transient_playing = false;
        }
        if !self.lock_color_range {
            self.manual_color_min = (sol.t_min_k - 273.15) as f32;
            self.manual_color_max = (sol.t_max_k - 273.15) as f32;
        }
        self.status_toast = diagnosis(self.lang, &sol);
        self.is_preview_solution = false;
        self.cooling_preset = CoolingEnvironmentPreset::from_h(self.scene_3d.h_conv_w_m2_k);
        if let Some(ep) = self.kreate_colors_for.take() {
            let peaks: Vec<(String, f64)> = sol
                .body_summaries
                .iter()
                .map(|b| (b.name.clone(), b.t_max_k))
                .collect();
            let (lo, hi, map) = (sol.t_min_k, sol.t_max_k, self.colormap);
            std::thread::spawn(move || {
                let _ = push_thermal_colors_to_kreate(&ep, &peaks, lo, hi, map);
            });
        }
        self.solution_3d = Some(Arc::new(sol));
        self.solution_fp = Some(scene_fp);
        self.solution_stale = false;
        self.sync_hidden_bodies_len();
        self.mesh_dirty_gpu = true;
    }

    /// The solve for the current inputs did not finish: whatever is on screen is older.
    fn solve_failed(&mut self, reason: &str) {
        self.queued_study = None;
        self.solution_stale = self.solution_3d.is_some();
        self.status_toast = format!(
            "{}: {reason}",
            self.lang.pick("3D 해석 오류", "3D solve failed")
        );
    }

    /// Synchronous 3D solve (used for MCP live bridge & headless showcase).
    ///
    /// Returns `false`, leaving the previous solution marked as outdated, when the solve fails.
    pub fn run_3d_solver(&mut self) -> bool {
        self.stop_active_job();
        self.queued_study = None;
        self.preview = None;
        self.commit_scene();
        let fp = scene_fingerprint(&self.scene_3d);
        match solve_thermal_3d(&self.scene_3d) {
            Ok(sol) => {
                self.apply_3d_solution(sol, fp);
                true
            }
            Err(e) => {
                self.solve_failed(&e.to_string());
                false
            }
        }
    }

    /// Runs `work` on a worker thread as the single active job, replacing any previous one.
    fn spawn_job(
        &mut self,
        spec: JobSpec,
        work: impl FnOnce(&JobHandle) -> AsyncJobOutput + Send + 'static,
    ) {
        self.stop_active_job();
        let handle = JobHandle {
            progress: Arc::new(AtomicU8::new(spec.start_pct)),
            stage: Arc::new(Mutex::new(
                self.lang.pick(spec.stage.0, spec.stage.1).to_string(),
            )),
            cancel: Arc::new(AtomicBool::new(false)),
        };
        let (tx, rx) = mpsc::channel();
        self.active_job = Some(ActiveAsyncJob {
            is_solve: spec.is_solve,
            scene_fp: spec.scene_fp,
            label_ko: spec.label.0.into(),
            label_en: spec.label.1.into(),
            progress_pct: Arc::clone(&handle.progress),
            stage_text: Arc::clone(&handle.stage),
            cancel_flag: Arc::clone(&handle.cancel),
            rx,
            started_at: Instant::now(),
        });
        std::thread::spawn(move || {
            let _ = tx.send(work(&handle));
        });
    }

    /// Non-blocking background 3D FVM/CFD/Transient solver with live progress & cancel support.
    pub fn start_3d_solver_async(&mut self) {
        self.commit_scene();
        self.preview = None;
        self.kreate_colors_for = None;
        let scene = self.scene_3d.clone();
        let lang = self.lang;
        self.spawn_job(
            JobSpec {
                is_solve: true,
                scene_fp: scene_fingerprint(&scene),
                label: ("3D 열해석 실행 중", "Solving 3D Thermal Field"),
                stage: ("3D FVM 솔버 시작 중...", "Starting 3D FVM solver..."),
                start_pct: 2,
            },
            move |job| {
                let res = solve_thermal_3d_with_progress(
                    &scene,
                    Some(job.cancel.as_ref()),
                    &|pct, msg| {
                        job.progress.store(pct, Ordering::Relaxed);
                        if let Ok(mut guard) = job.stage.lock() {
                            *guard = solver_stage_text(lang, pct, msg);
                        }
                    },
                );
                AsyncJobOutput::Thermal3D(res.map(Box::new).map_err(|e| e.to_string()))
            },
        );
    }

    /// Starts a study, or queues it until the running solve has delivered the solution it needs.
    pub fn request_study(&mut self, kind: StudyKind) {
        let solving = self.active_job.as_ref().is_some_and(|j| j.is_solve);
        if solving {
            self.queued_study = Some(kind);
            self.status_toast = self
                .lang
                .pick(
                    "진행 중인 3D 해석이 끝나면 이어서 실행합니다",
                    "Queued — starts as soon as the running solve finishes",
                )
                .into();
            return;
        }
        let scene = self.scene_3d.clone();
        let spec = |label, stage, start_pct| JobSpec {
            is_solve: false,
            scene_fp: scene_fingerprint(&scene),
            label,
            stage,
            start_pct,
        };
        match kind {
            StudyKind::MeshConvergence => self.spawn_job(
                spec(
                    ("격자 수렴성 GCI 분석 중", "Running Mesh GCI Study"),
                    (
                        "ASME V&V 20 격자 수렴성 (20/30/42) 계산 중...",
                        "ASME V&V 20 mesh convergence (20/30/42)...",
                    ),
                    10,
                ),
                move |_| {
                    AsyncJobOutput::MeshConvergence(
                        run_mesh_convergence_study(&scene, &[20, 30, 42])
                            .map_err(|e| e.to_string()),
                    )
                },
            ),
            StudyKind::DoeMatrix => {
                let template = self.doe_template;
                self.spawn_job(
                    spec(
                        (
                            "다중 시나리오 DOE 병렬 해석 중",
                            "Running Parallel DOE Matrix",
                        ),
                        (
                            "병렬 DOE 파레토 매트릭스 실행 중...",
                            "Running the DOE matrix in parallel...",
                        ),
                        12,
                    ),
                    move |_| {
                        let scenarios = build_doe_template_scenarios(&scene, template);
                        AsyncJobOutput::DoeMatrix(
                            run_doe_matrix(&scene, template.label_en(), &scenarios, 22)
                                .map_err(|e| e.to_string()),
                        )
                    },
                )
            }
            StudyKind::RcNetwork => self.spawn_job(
                spec(
                    ("Foster/Cauer RC 추출 중", "Extracting Foster/Cauer RC"),
                    (
                        "Foster/Cauer 4단 RC 열회로망 & SPICE 추출 중...",
                        "Extracting 4-stage Foster/Cauer network & SPICE...",
                    ),
                    15,
                ),
                move |_| {
                    AsyncJobOutput::RcNetwork(
                        extract_rc_thermal_network(&scene, 4).map_err(|e| e.to_string()),
                    )
                },
            ),
            StudyKind::VvBenchmarks => self.spawn_job(
                spec(
                    ("NAFEMS V&V 검증 중", "Running NAFEMS V&V Suite"),
                    (
                        "NAFEMS / 해석해 V&V 벤치마크 검증 중...",
                        "NAFEMS / analytic V&V benchmarks...",
                    ),
                    15,
                ),
                |_| AsyncJobOutput::VvBenchmarks(run_vv_benchmarks().map_err(|e| e.to_string())),
            ),
            StudyKind::Airflow3d => {
                let Some(sol) = self.solution_3d.clone() else {
                    return;
                };
                let cfg = self.cae.cfd3d_cfg.clone();
                self.spawn_job(
                    spec(
                        ("3D 공기 유동 해석 중", "Solving 3D Airflow"),
                        (
                            "3D Navier-Stokes 유동 해석 중...",
                            "Solving 3D Navier-Stokes airflow...",
                        ),
                        15,
                    ),
                    move |_| {
                        AsyncJobOutput::Airflow3d(
                            solve_cfd_3d_navier_stokes(&sol, &cfg).map(Box::new),
                        )
                    },
                )
            }
        }
    }

    pub fn start_mesh_convergence_async(&mut self) {
        self.request_study(StudyKind::MeshConvergence);
    }

    pub fn start_doe_matrix_async(&mut self) {
        self.request_study(StudyKind::DoeMatrix);
    }

    pub fn start_rc_network_async(&mut self) {
        self.request_study(StudyKind::RcNetwork);
    }

    pub fn start_vv_benchmarks_async(&mut self) {
        self.request_study(StudyKind::VvBenchmarks);
    }

    /// Polls any background solver job; returns `true` while a job is running or just finished (so UI redraws).
    pub fn poll_async_job(&mut self) -> bool {
        let Some(ref job) = self.active_job else {
            return false;
        };
        let (is_solve, scene_fp) = (job.is_solve, job.scene_fp);
        let elapsed = job.started_at.elapsed().as_secs_f32();
        let out = match job.rx.try_recv() {
            Ok(out) => out,
            Err(mpsc::TryRecvError::Empty) => return true,
            Err(mpsc::TryRecvError::Disconnected) => {
                // The worker died without an answer (panic): say so instead of going quiet.
                self.active_job = None;
                let reason = self.lang.pick(
                    "내부 오류로 작업이 중단되었습니다",
                    "the worker stopped because of an internal error",
                );
                if is_solve {
                    self.solve_failed(reason);
                } else {
                    self.status_toast =
                        format!("{}: {reason}", self.lang.pick("작업 실패", "Job failed"));
                }
                return true;
            }
        };
        self.active_job = None;
        let lang = self.lang;
        let failed = |what_ko: &str, what_en: &str, e: String| {
            format!("{}: {e}", lang.pick(what_ko, what_en))
        };
        match out {
            AsyncJobOutput::Thermal3D(Ok(sol)) => {
                self.apply_3d_solution(*sol, scene_fp);
                if let Some(kind) = self.queued_study.take() {
                    self.request_study(kind);
                }
            }
            AsyncJobOutput::Thermal3D(Err(e)) => self.solve_failed(&e),
            AsyncJobOutput::MeshConvergence(Ok(study)) => {
                self.status_toast = format!(
                    "[GCI {elapsed:.1}s] {}",
                    lang.pick(&study.summary_ko, &study.summary_en)
                );
                self.convergence_study = Some(study);
            }
            AsyncJobOutput::MeshConvergence(Err(e)) => {
                self.status_toast = failed("격자 수렴성 오류", "Mesh convergence failed", e);
            }
            AsyncJobOutput::DoeMatrix(Ok(res)) => {
                self.status_toast = format!(
                    "[DOE {elapsed:.1}s] {}",
                    lang.pick(&res.summary_ko, &res.summary_en)
                );
                self.doe_result = Some(res);
                self.doe_fp = scene_fp;
            }
            AsyncJobOutput::DoeMatrix(Err(e)) => {
                self.status_toast = failed("DOE 오류", "DOE failed", e);
            }
            AsyncJobOutput::RcNetwork(Ok(rc)) => {
                self.status_toast = format!(
                    "[RC {elapsed:.1}s] {}",
                    lang.pick(&rc.summary_ko, &rc.summary_en)
                );
                self.rc_network = Some(rc);
            }
            AsyncJobOutput::RcNetwork(Err(e)) => {
                self.status_toast = failed("RC 추출 오류", "RC extraction failed", e);
            }
            AsyncJobOutput::VvBenchmarks(Ok(suite)) => {
                self.status_toast = format!(
                    "[V&V {elapsed:.1}s] {}",
                    lang.pick(&suite.summary_ko, &suite.summary_en)
                );
                self.vv_benchmarks = Some(suite);
            }
            AsyncJobOutput::VvBenchmarks(Err(e)) => {
                self.status_toast = failed("V&V 오류", "V&V failed", e);
            }
            AsyncJobOutput::Airflow3d(Ok(flow)) => {
                self.status_toast = format!(
                    "{} | {}",
                    lang.pick(
                        "3D 유동 해석 완료 — 3D 뷰포트에서 유선·부력 플룸을 확인하세요",
                        "3D airflow done — inspect streamlines & plume in the 3D tab",
                    ),
                    cfd_state_text(&flow, lang)
                );
                self.cae.cfd3d_result = Some(*flow);
                self.cae.cfd3d_dirty_gpu = true;
                self.show_cfd_arrows = true;
            }
            AsyncJobOutput::Airflow3d(Err(e)) => {
                self.status_toast = failed("3D 유동 해석 오류", "3D airflow failed", e);
            }
            AsyncJobOutput::AutoTune(Ok(out)) => self.finish_autotune(*out),
            AsyncJobOutput::ClosedLoop(Ok(out)) => self.finish_closed_loop(*out),
            AsyncJobOutput::ClosedLoop(Err(e)) => {
                self.status_toast = failed("폐루프 최적화 오류", "Closed-loop search failed", e);
            }
            AsyncJobOutput::AutoTune(Err(e)) => {
                self.status_toast = failed("자동 설계 오류", "Auto-tune failed", e);
            }
        }
        true
    }

    /// The DOE table was computed for other inputs than the ones on screen.
    pub fn doe_is_outdated(&self) -> bool {
        self.doe_result.is_some() && self.solution_fp.is_some_and(|fp| fp != self.doe_fp)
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
                                self.status_toast = format!(
                                    "{}: {e}",
                                    self.lang.pick("업데이트 확인 오류", "Update check failed")
                                );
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
                                self.status_toast = format!(
                                    "{}: {e}",
                                    self.lang
                                        .pick("업데이트 설치 오류", "Update install failed")
                                );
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

    pub fn handle_dropped_file(&mut self, path: &std::path::Path) {
        let ext = path
            .extension()
            .and_then(|s| s.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        match ext.as_str() {
            e if CAD_EXTENSIONS.contains(&e) => {
                self.load_mesh_file(path);
                self.sidebar_3d_tab = Sidebar3DTab::Geometry;
            }
            #[cfg(not(target_os = "android"))]
            "kthermo" | "json" => {
                self.open_project_file(path);
            }
            _ => {
                self.status_toast = format!(
                    "{}: {}",
                    self.lang.pick(
                        "지원하지 않는 파일 형식입니다 (.kreate/.glb/.gltf/.3mf/.ply/.fbx/.step/.iges/.stl/.obj/.kthermo 지원)",
                        "Unsupported file type (.kreate/.glb/.gltf/.3mf/.ply/.fbx/.step/.iges/.stl/.obj/.kthermo)",
                    ),
                    path.display()
                );
            }
        }
    }

    /// Opens a `.kthermo` project; a file that cannot be read leaves the workspace untouched.
    #[cfg(not(target_os = "android"))]
    pub fn open_project_file(&mut self, path: &std::path::Path) -> bool {
        match load_project(path) {
            Ok(proj) => {
                let name = proj.name.clone();
                self.load_from_project(proj);
                record_recent_project(path, &name);
                self.recent_projects = load_recent_projects();
                self.tab = WorkspaceTab::Thermal3D;
                self.status_toast = format!(
                    "{}: {name}",
                    self.lang.pick("프로젝트 불러오기 완료", "Project opened")
                );
                true
            }
            Err(e) => {
                self.status_toast = format!(
                    "{}: {e}",
                    self.lang.pick("프로젝트 열기 오류", "Cannot open project")
                );
                false
            }
        }
    }

    #[cfg(not(target_os = "android"))]
    pub fn save_project_file(&mut self, path: &std::path::Path) -> bool {
        match save_project(path, &self.to_project()) {
            Ok(()) => {
                record_recent_project(path, &self.scene_3d.title);
                self.recent_projects = load_recent_projects();
                self.last_exported_path = Some(path.to_path_buf());
                self.status_toast = format!(
                    "{}: {}",
                    self.lang.pick("프로젝트 저장 완료", "Project saved"),
                    path.display()
                );
                true
            }
            Err(e) => {
                self.status_toast = format!(
                    "{}: {e}",
                    self.lang.pick("프로젝트 저장 오류", "Cannot save project")
                );
                false
            }
        }
    }

    pub fn run_cycle_solver(&mut self) {
        self.autosave_dirty = true;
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
                // Keep no numbers of the previous inputs next to the new ones.
                self.cycle_result = None;
                self.sweep_result.points.clear();
                self.status_toast = format!(
                    "{}: {e}",
                    self.lang.pick("사이클 해석 오류", "Cycle solve failed")
                );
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
                    let (port, n) = (ep.port, snap.objects.len());
                    self.status_toast = match self.lang {
                        Lang::Ko => format!("Kreate 연결됨 (포트 {port}, 메쉬 {n}개 감지)"),
                        Lang::En => format!("Kreate connected (port {port}, {n} meshes)"),
                    };
                    self.kreate_objects = snap.objects;
                }
                Err(e) => {
                    self.status_toast = format!(
                        "{}: {e}",
                        self.lang.pick("Kreate 조회 실패", "Kreate query failed")
                    );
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
            self.status_toast = self
                .lang
                .pick("Kreate가 실행 중이지 않습니다.", "Kreate is not running.")
                .into();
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
                let r = self.kreate_contact_tim_r_mm2;
                self.status_toast = match self.lang {
                    Lang::Ko => format!(
                        "Kreate 접촉/간섭 자동감지 완료: 접촉쌍 {n_touch}개(TIM R''_c={r:.0} mm²·K/W 적용), 간섭 {n_cross}건"
                    ),
                    Lang::En => format!(
                        "Kreate contacts detected: {n_touch} touching pairs (TIM R''_c={r:.0} mm²·K/W), {n_cross} interferences"
                    ),
                };
            }
            Err(e) => {
                self.status_toast = format!(
                    "{}: {e}",
                    self.lang.pick("접촉 감지 실패", "Contact detection failed")
                )
            }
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
                self.adopt_kreate_bodies("Kreate Live CAD".into(), bodies, Some(ifaces));
                self.start_3d_solver_async();
                self.kreate_colors_for = self.kreate_auto_push_colors.then_some(ep);
                self.tab = WorkspaceTab::Thermal3D;
            }
            Err(e) => {
                self.status_toast = e;
            }
        }
    }

    /// Puts bodies received from Kreate into the scene, keeping ambient, cooling and criteria.
    ///
    /// A repeated sync of the same document only updates geometry; the first one replaces the
    /// model, so it is undoable and drops everything computed for the old bodies.
    fn adopt_kreate_bodies(
        &mut self,
        title: String,
        bodies: Vec<BodyPart>,
        contacts: Option<Vec<ContactInterface>>,
    ) {
        let same_document = !self.scene_from_preset && self.scene_3d.title == title;
        let mut scene = self.scene_3d.clone();
        scene.bodies = bodies;
        scene.title = title;
        if let Some(c) = contacts {
            scene.contact_interfaces = c;
        }
        if same_document {
            self.scene_3d = scene;
            self.sync_hidden_bodies_len();
            self.selected_body_3d = None;
        } else {
            self.replace_scene(scene, None);
        }
    }

    /// Applies the currently synced `kreate-collab` remote/mobile document into `scene_3d` and solves.
    pub fn apply_kreate_collab_scene(&mut self, refit_camera: bool) {
        let Some(ref link) = self.kreate_collab_link else {
            self.status_toast = self
                .lang
                .pick(
                    "연결된 Kreate 협업 세션이 없습니다.",
                    "No Kreate collaboration session is connected.",
                )
                .into();
            return;
        };
        if !link.is_live() {
            self.status_toast = self
                .lang
                .pick(
                    "Kreate 협업 세션의 초기 씬 수신을 기다리는 중입니다.",
                    "Waiting for the first scene of the Kreate session.",
                )
                .into();
            return;
        }
        let summaries = link.object_summaries();
        for o in &summaries {
            self.kreate_assignments
                .entry(o.name.clone())
                .or_insert_with(|| KreateThermalAssignment {
                    material: infer_material_from_name(&o.name)
                        .unwrap_or(SolidMaterialId::Aluminum6063),
                    heat_power_w: 0.0,
                    fixed_temperature_c: None,
                });
        }
        self.kreate_objects = summaries;
        match link.extract_bodies(SolidMaterialId::Aluminum6063, &self.kreate_assignments) {
            Ok(bodies) => {
                let count = bodies.len();
                let edits = link.edits();
                let title = format!("Kreate Live Session ({})", link.address());
                self.adopt_kreate_bodies(title, bodies, None);
                if refit_camera {
                    let (mn, mx) = self.scene_3d.bounds();
                    self.camera.fit_bounds(mn, mx);
                }
                self.start_3d_solver_async();
                self.status_toast = match self.lang {
                    Lang::Ko => format!(
                        "Kreate 실시간 협업 세션 동기화 완료 ({count}개 부품 · 편집 #{edits})"
                    ),
                    Lang::En => {
                        format!("Kreate live session synced ({count} bodies · edit #{edits})")
                    }
                };
            }
            Err(e) => {
                self.status_toast = format!(
                    "{}: {e}",
                    self.lang.pick(
                        "Kreate 협업 씬 추출 실패",
                        "Cannot read the Kreate live scene"
                    )
                );
            }
        }
    }

    /// Live Auto-Sync Watcher:
    /// 1) Polls `kreate-collab` remote/mobile session (`TCP 7878`) every frame when connected.
    /// 2) Polls local `bridge.json` every 1.5s when `kreate_auto_watch` is enabled.
    pub fn tick_kreate_live_watch(&mut self) -> bool {
        let mut active = false;
        let lang = self.lang;

        // 1. Live kreate-collab session polling (Desktop LAN & Android mobile!)
        if let Some(ref mut link) = self.kreate_collab_link {
            let events = link.poll();
            active = !events.is_empty();
            let mut updated_edit: Option<u64> = None;
            for ev in events {
                match ev {
                    KreateSessionEvent::Joined { site, peers } => {
                        self.kreate_collab_status = match lang {
                            Lang::Ko => format!("● 연결됨 (Site #{site} · 참여자 {peers}명)"),
                            Lang::En => format!("● Connected (site #{site} · {peers} peers)"),
                        };
                    }
                    KreateSessionEvent::WaitingForScene => {
                        self.kreate_collab_status = lang
                            .pick(
                                "⏳ 릴레이 접속됨 — Kreate 호스트의 초기 씬 전송 대기 중...",
                                "⏳ Relay joined — waiting for the host's first scene...",
                            )
                            .into();
                    }
                    KreateSessionEvent::SceneUpdated { body_count, edits } => {
                        self.kreate_collab_status = match lang {
                            Lang::Ko => {
                                format!("● 실시간 동기화 중 ({body_count}개 부품 · 편집 #{edits})")
                            }
                            Lang::En => {
                                format!("● Live sync ({body_count} bodies · edit #{edits})")
                            }
                        };
                        updated_edit = Some(edits);
                    }
                    KreateSessionEvent::Offline(reason) => {
                        self.kreate_collab_status = format!(
                            "⚠ {}: {reason}",
                            lang.pick("오프라인/재연결 대기", "Offline, reconnecting")
                        );
                    }
                }
            }
            if let Some(edits) = updated_edit {
                if self.kreate_collab_auto_solve {
                    self.apply_kreate_collab_scene(edits == 0);
                } else if let Some(ref link) = self.kreate_collab_link {
                    self.kreate_objects = link.object_summaries();
                }
            }
        }

        // 2. Local bridge.json watcher (1.5s interval). The request runs on a worker because a
        // busy Kreate can take seconds to answer.
        if !self.kreate_auto_watch {
            self.kreate_poll_rx = None;
            return active;
        }
        if let Some(ref rx) = self.kreate_poll_rx {
            match rx.try_recv() {
                Ok(polled) => {
                    self.kreate_poll_rx = None;
                    active |= self.apply_kreate_poll(polled);
                }
                Err(mpsc::TryRecvError::Empty) => return active,
                Err(mpsc::TryRecvError::Disconnected) => self.kreate_poll_rx = None,
            }
        }
        if self
            .kreate_last_poll
            .is_some_and(|last| last.elapsed().as_millis() < 1500)
        {
            return active;
        }
        self.kreate_last_poll = Some(Instant::now());
        let known = self.kreate_endpoint.clone();
        let (tx, rx) = mpsc::channel();
        std::thread::spawn(move || {
            // An endpoint that stopped answering is stale (Kreate restarted on another port).
            let polled = known
                .and_then(|ep| fetch_kreate_snapshot(&ep).ok().map(|s| (ep, s)))
                .or_else(|| {
                    discover_kreate()
                        .and_then(|ep| fetch_kreate_snapshot(&ep).ok().map(|s| (ep, s)))
                });
            let _ = tx.send(polled);
        });
        self.kreate_poll_rx = Some(rx);
        active
    }

    /// Returns `true` when Kreate appeared, vanished or changed its document.
    fn apply_kreate_poll(&mut self, polled: Option<(KreateEndpoint, KreateSceneSnapshot)>) -> bool {
        let Some((ep, snap)) = polled else {
            return self.kreate_endpoint.take().is_some();
        };
        let appeared = self.kreate_endpoint.as_ref().map(|e| e.port) != Some(ep.port);
        self.kreate_endpoint = Some(ep);
        let changed = self
            .kreate_last_fingerprint
            .is_some_and(|prev| prev != snap.fingerprint);
        self.kreate_last_fingerprint = Some(snap.fingerprint);
        self.kreate_objects = snap.objects;
        if changed {
            self.pull_from_kreate_and_solve(false);
        }
        appeared || changed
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
                self.eos_state = None;
                self.status_toast = format!(
                    "{}: {e}",
                    self.lang
                        .pick("물성 계산 불가", "Property state not available")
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
    let prop = fonts
        .families
        .entry(egui::FontFamily::Proportional)
        .or_default();
    prop.insert(0, "Pretendard".into());
    // Plex Mono has symbols (✓ …) that none of the other proportional fallbacks contain.
    prop.push("PlexMono".into());
    let mono = fonts
        .families
        .entry(egui::FontFamily::Monospace)
        .or_default();
    mono.insert(0, "PlexMono".into());
    mono.insert(1, "Pretendard".into());
    ctx.set_fonts(fonts);

    let mut style = (*ctx.style_of(egui::Theme::Dark)).clone();
    style.visuals = egui::Visuals::dark();
    style.visuals.panel_fill = Color32::from_rgb(18, 22, 31);
    style.visuals.window_fill = Color32::from_rgb(22, 27, 38);
    style.visuals.extreme_bg_color = Color32::from_rgb(11, 14, 21);
    style.visuals.widgets.noninteractive.bg_fill = Color32::from_rgb(26, 32, 45);
    style.visuals.widgets.inactive.bg_fill = Color32::from_rgb(32, 40, 56);
    style.visuals.widgets.hovered.bg_fill = Color32::from_rgb(46, 58, 82);
    style.visuals.widgets.active.bg_fill = Color32::from_rgb(245, 132, 54);
    style.visuals.selection.bg_fill = Color32::from_rgb(42, 118, 186);
    style.spacing.item_spacing = Vec2::new(7.0, 6.0);
    style.spacing.button_padding = Vec2::new(10.0, 6.0);
    ctx.set_style_of(egui::Theme::Dark, style);
    ctx.set_theme(egui::ThemePreference::Dark);
}

/// Global keyboard shortcuts, inactive while a text field is edited.
fn handle_shortcuts(ctx: &egui::Context, state: &mut AppState) {
    // Sliders and buttons keep the focus after a click; only text entry needs the keys.
    if !ctx.text_edit_focused() {
        let focused = ctx.egui_wants_keyboard_input();
        let (f5, key_r, k1, k2, k3, k4, space, undo, redo) = ctx.input(|i| {
            let cmd = i.modifiers.command || i.modifiers.ctrl;
            (
                i.key_pressed(egui::Key::F5),
                !cmd && i.key_pressed(egui::Key::R),
                !cmd && i.key_pressed(egui::Key::Num1),
                !cmd && i.key_pressed(egui::Key::Num2),
                !cmd && i.key_pressed(egui::Key::Num3),
                !cmd && i.key_pressed(egui::Key::Num4),
                // Space presses the focused button.
                !cmd && !focused && i.key_pressed(egui::Key::Space),
                cmd && !i.modifiers.shift && i.key_pressed(egui::Key::Z),
                (cmd && i.key_pressed(egui::Key::Y))
                    || (cmd && i.modifiers.shift && i.key_pressed(egui::Key::Z)),
            )
        });
        // The history holds 3D scenes; on other tabs it would change something off screen.
        let scene_visible = matches!(
            state.tab,
            WorkspaceTab::Thermal3D | WorkspaceTab::CommercialCae
        );
        if undo && scene_visible {
            state.undo_3d();
        } else if redo && scene_visible {
            state.redo_3d();
        } else if state.tab == WorkspaceTab::Thermal3D {
            if f5 {
                state.start_3d_solver_async();
            } else if key_r {
                let (mn, mx) = state.scene_3d.bounds();
                state.camera.fit_bounds(mn, mx);
                state.camera.set_preset(CameraViewPreset::Iso);
            } else if k1 {
                state.camera.set_preset(CameraViewPreset::Iso);
            } else if k2 {
                state.camera.set_preset(CameraViewPreset::Top);
            } else if k3 {
                state.camera.set_preset(CameraViewPreset::Front);
            } else if k4 {
                state.camera.set_preset(CameraViewPreset::Right);
            } else if space
                && state
                    .solution_3d
                    .as_ref()
                    .is_some_and(|s| s.transient_frames.len() >= 2)
            {
                state.transient_playing = !state.transient_playing;
            }
        }
    }
}

pub fn draw_app_ui(
    root_ui: &mut egui::Ui,
    state: &mut AppState,
    viewport_tex: Option<egui::TextureId>,
    scalar_range: (f32, f32),
) -> Option<(u32, u32)> {
    let ctx = root_ui.ctx().clone();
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
                style.spacing.slider_rail_height = 10.0;
            } else {
                style.spacing.interact_size = Vec2::new(40.0, 18.0);
                style.spacing.button_padding = Vec2::new(10.0, 6.0);
                style.spacing.item_spacing = Vec2::new(7.0, 6.0);
                style.spacing.slider_rail_height = 8.0;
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

    handle_shortcuts(&ctx, state);

    // Helper closure for the Auto-Update pill label & colors (shared by Mobile & Desktop top bars)
    let update_pill_spec = |state: &AppState| -> (String, Color32, Color32) {
        match &state.update_status {
            UpdateUiStatus::Checking => (
                state.lang.pick("확인중...", "Checking...").to_string(),
                Color32::from_rgb(30, 58, 95),
                Color32::from_rgb(125, 211, 252),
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
                    Color32::from_rgb(186, 230, 253),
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
                Color32::from_rgb(148, 163, 184),
            ),
        }
    };

    // --- Top Bar (Clean single-row Mobile App Bar vs Full Desktop Header) ---
    if is_mobile {
        egui::Panel::top("kthermo_mobile_top_bar")
            .exact_size(50.0 + insets.top)
            .frame(
                egui::Frame::NONE
                    .fill(Color32::from_rgb(15, 20, 31))
                    .stroke(Stroke::new(1.0, Color32::from_rgb(32, 42, 62)))
                    .inner_margin(egui::Margin {
                        left: 10,
                        right: 10,
                        top: 6 + insets.top.round() as i8,
                        bottom: 6,
                    }),
            )
            .show(root_ui, |ui| {
                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing.x = 6.0;
                    ui.label(
                        RichText::new("🔥 KThermo")
                            .size(16.0)
                            .strong()
                            .color(Color32::from_rgb(255, 168, 76)),
                    );
                    // Always-visible installed version pill (tapping opens Update & Version Info)
                    if ui
                        .add(
                            egui::Button::new(
                                RichText::new(format!("v{CURRENT_VERSION}"))
                                    .size(10.8)
                                    .strong()
                                    .monospace()
                                    .color(Color32::from_rgb(125, 211, 252)),
                            )
                            .fill(Color32::from_rgb(22, 34, 54))
                            .stroke(Stroke::new(1.0, Color32::from_rgb(48, 72, 108)))
                            .corner_radius(10.0)
                            .min_size(Vec2::new(0.0, 26.0)),
                        )
                        .clicked()
                    {
                        state.mobile_menu_open = false;
                        state.update_modal_open = true;
                        if matches!(state.update_status, UpdateUiStatus::Idle) {
                            state.start_update_check_async(true);
                        }
                    }

                    let mode_lbl = if state.ux_level == UxLevel::Beginner {
                        state.lang.pick("초보", "Easy")
                    } else {
                        state.lang.pick("전문", "Pro")
                    };
                    if ui
                        .add(
                            egui::Button::new(
                                RichText::new(mode_lbl)
                                    .size(10.8)
                                    .strong()
                                    .color(Color32::from_rgb(186, 230, 253)),
                            )
                            .fill(Color32::from_rgb(28, 44, 68))
                            .corner_radius(8.0)
                            .min_size(Vec2::new(0.0, 28.0)),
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
                                    .size(11.8)
                                    .strong()
                                    .color(Color32::WHITE),
                                )
                                .fill(if menu_active {
                                    Color32::from_rgb(38, 102, 168)
                                } else {
                                    Color32::from_rgb(34, 43, 62)
                                })
                                .corner_radius(8.0)
                                .min_size(Vec2::new(0.0, 32.0)),
                            )
                            .clicked()
                        {
                            state.mobile_menu_open = !state.mobile_menu_open;
                        }

                        // Actionable Update Notification Pill (shown when update available/downloading/installed)
                        if matches!(
                            state.update_status,
                            UpdateUiStatus::Available
                                | UpdateUiStatus::Downloading
                                | UpdateUiStatus::Installed
                                | UpdateUiStatus::Checking
                        ) {
                            let (upd_label, upd_bg, upd_fg) = update_pill_spec(state);
                            if ui
                                .add(
                                    egui::Button::new(
                                        RichText::new(upd_label).size(10.8).strong().color(upd_fg),
                                    )
                                    .fill(upd_bg)
                                    .corner_radius(8.0)
                                    .min_size(Vec2::new(0.0, 30.0)),
                                )
                                .clicked()
                            {
                                state.mobile_menu_open = false;
                                state.update_modal_open = true;
                            }
                        }

                        // Quick Undo button on mobile top bar when history exists
                        if !state.undo_stack.is_empty()
                            && ui
                                .add(
                                    egui::Button::new(
                                        RichText::new(state.lang.pick("취소", "Undo")).size(11.2),
                                    )
                                    .corner_radius(8.0)
                                    .min_size(Vec2::new(0.0, 30.0)),
                                )
                                .clicked()
                        {
                            state.undo_3d();
                        }
                    });
                });
            });
    } else {
        egui::Panel::top("kthermo_top_bar")
            .frame(
                egui::Frame::NONE
                    .fill(Color32::from_rgb(16, 21, 32))
                    .stroke(Stroke::new(1.0, Color32::from_rgb(32, 42, 62)))
                    .inner_margin(egui::Margin::symmetric(10, 5)),
            )
            .show(root_ui, |ui| {
                // Row 1: Brand + 5 main workspace tabs + Beginner/Expert toggle | right: vX.Y.Z, Lang, Mobile, A+/A-
                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing.x = 6.0;
                    ui.label(
                        RichText::new("🔥 KThermo")
                            .size(16.5)
                            .strong()
                            .color(Color32::from_rgb(255, 168, 76)),
                    );
                    ui.separator();

                    for t in [
                        WorkspaceTab::Thermal3D,
                        WorkspaceTab::Cycles,
                        WorkspaceTab::PropsAndHx,
                        WorkspaceTab::KreateMcp,
                        WorkspaceTab::CommercialCae,
                    ] {
                        let selected = state.tab == t;
                        let btn = egui::Button::new(
                            RichText::new(t.label(state.lang))
                                .size(12.2)
                                .color(if selected {
                                    Color32::WHITE
                                } else {
                                    Color32::from_rgb(190, 200, 218)
                                }),
                        )
                        .fill(if selected {
                            Color32::from_rgb(38, 102, 168)
                        } else {
                            Color32::from_rgb(28, 34, 48)
                        });
                        if ui.add(btn).clicked() {
                            state.tab = t;
                        }
                    }

                    ui.separator();

                    let is_beg = state.ux_level == UxLevel::Beginner;
                    if ui
                        .selectable_label(
                            is_beg,
                            state.lang.pick("🌱 초보자", "🌱 Beginner"),
                        )
                        .on_hover_text(state.lang.pick(
                            "직관적인 슬라이더와 자동 추천 중심으로 쉽게 조작합니다",
                            "Guided presets, intuitive cooling selectors, and plain-language diagnostics",
                        ))
                        .clicked()
                    {
                        state.ux_level = UxLevel::Beginner;
                    }
                    if ui
                        .selectable_label(
                            !is_beg,
                            state.lang.pick("🔬 전문가", "🔬 Expert"),
                        )
                        .on_hover_text(state.lang.pick(
                            "격자 해상도, 비선형 T⁴ 복사, 과도해석(SDIRK2), 부품별 경계조건 및 엑서지 파괴량을 직접 제어합니다",
                            "Full control over mesh resolution, T^4 radiation, SDIRK2 transient steps, and exergy audit",
                        ))
                        .clicked()
                    {
                        state.ux_level = UxLevel::Expert;
                    }

                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        ui.spacing_mut().item_spacing.x = 5.0;
                        let (upd_label, upd_bg, upd_fg) = update_pill_spec(state);
                        if ui
                            .add(
                                egui::Button::new(
                                    RichText::new(upd_label).size(11.0).strong().color(upd_fg),
                                )
                                .fill(upd_bg)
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

                        if ui
                            .small_button(match state.lang {
                                Lang::Ko => "EN",
                                Lang::En => "한국어",
                            })
                            .clicked()
                        {
                            state.switch_language();
                        }
                        if ui
                            .small_button(state.lang.pick("모바일", "Mobile"))
                            .on_hover_text(state.lang.pick(
                                "모바일 터치 UI 레이아웃(하단 탭바·바텀시트·터치 HUD)으로 전환",
                                "Switch to Mobile Touch UI layout (Bottom Nav, Bottom Sheet, Touch HUD)",
                            ))
                            .clicked()
                        {
                            state.mobile_ui_preview = true;
                            state.mobile_sheet_snap = MobileSheetSnap::Collapsed;
                        }
                        if ui.small_button("A+").clicked() {
                            state.ui_scale = (state.ui_scale + 0.1).min(1.6);
                            ctx.set_zoom_factor(state.ui_scale);
                        }
                        if ui.small_button("A-").clicked() {
                            state.ui_scale = (state.ui_scale - 0.1).max(0.8);
                            ctx.set_zoom_factor(state.ui_scale);
                        }
                    });
                });

                ui.add_space(3.0);

                // Row 2: Slim Utility Bar (Home / Assistant | right: Undo / Redo / Save / Open / Kreate / MCP)
                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing.x = 6.0;
                    if ui
                        .selectable_label(
                            state.home_launcher_open,
                            RichText::new(state.lang.pick("◎ 작업 홈", "◎ Home")).size(11.5),
                        )
                        .on_hover_text(state.lang.pick(
                            "작업 목적별 시작 화면 및 최근 프로젝트 열기",
                            "Open goal-driven Home Launcher & recent projects",
                        ))
                        .clicked()
                    {
                        state.home_launcher_open = !state.home_launcher_open;
                    }
                    if ui
                        .selectable_label(
                            state.assistant_open,
                            RichText::new(state.lang.pick("⚡ 설계 도우미", "⚡ Assistant"))
                                .size(11.5),
                        )
                        .on_hover_text(state.lang.pick(
                            "자연어 명령으로 목표 온도·소재·냉각을 즉시 조절합니다 (오프라인 동작)",
                            "Control target temp, material & cooling via natural language (offline)",
                        ))
                        .clicked()
                    {
                        state.assistant_open = !state.assistant_open;
                        if state.assistant_open {
                            state.tab = WorkspaceTab::Thermal3D;
                        }
                    }

                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        ui.spacing_mut().item_spacing.x = 6.0;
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

                        #[cfg(not(target_os = "android"))]
                        {
                            if ui
                                .small_button(state.lang.pick("▣ 저장", "▣ Save"))
                                .on_hover_text(state.lang.pick(
                                    "현재 3D 열해석·사이클·습공기·Kreate 부품 설정 전체를 .kthermo 프로젝트 파일로 저장",
                                    "Save workspace to .kthermo project file",
                                ))
                                .clicked()
                            {
                                if let Some(path) = rfd::FileDialog::new()
                                    .set_file_name("project.kthermo")
                                    .add_filter("KThermo Project", &["kthermo", "json"])
                                    .save_file()
                                {
                                    state.save_project_file(&path);
                                }
                            }
                            if ui
                                .small_button(state.lang.pick("▣ 열기", "▣ Open"))
                                .on_hover_text(state.lang.pick(
                                    ".kthermo 프로젝트 파일 불러오기",
                                    "Open .kthermo project file",
                                ))
                                .clicked()
                            {
                                if let Some(path) = rfd::FileDialog::new()
                                    .add_filter("KThermo Project", &["kthermo", "json"])
                                    .pick_file()
                                {
                                    state.open_project_file(&path);
                                }
                            }
                        }

                        let kreate_col = if state.kreate_endpoint.is_some() {
                            Color32::from_rgb(74, 222, 128)
                        } else {
                            Color32::from_rgb(148, 163, 184)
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
                                    RichText::new(kreate_txt).size(11.0).color(kreate_col),
                                )
                                .small(),
                            )
                            .clicked()
                        {
                            state.refresh_kreate();
                            state.tab = WorkspaceTab::KreateMcp;
                        }

                        if let Some(port) = state.local_bridge_port {
                            ui.label(
                                RichText::new(format!("MCP :{port}"))
                                    .size(10.8)
                                    .color(Color32::from_rgb(96, 185, 255)),
                            );
                        }
                    });
                });
            });
    }

    // --- Bottom Bar: Native 5-Tab Mobile Navigation Bar vs Desktop Status Bar ---
    if is_mobile {
        egui::Panel::bottom("kthermo_mobile_nav")
            .exact_size(62.0 + insets.bottom)
            .frame(
                egui::Frame::NONE
                    .fill(Color32::from_rgb(14, 19, 30))
                    .stroke(Stroke::new(1.0, Color32::from_rgb(36, 48, 70)))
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
                                Color32::from_rgb(24, 58, 104)
                            } else {
                                Color32::TRANSPARENT
                            };
                            let fg = if selected {
                                Color32::WHITE
                            } else {
                                Color32::from_rgb(148, 163, 184)
                            };
                            let accent = if selected {
                                Color32::from_rgb(56, 189, 248)
                            } else {
                                Color32::from_rgb(100, 116, 139)
                            };
                            let btn = egui::Button::new(
                                RichText::new(format!("{}\n{}", badge, t.short_label(state.lang)))
                                    .size(10.8)
                                    .strong()
                                    .color(fg),
                            )
                            .fill(bg)
                            .stroke(if selected {
                                Stroke::new(1.0, accent)
                            } else {
                                Stroke::NONE
                            })
                            .corner_radius(10.0)
                            .min_size(Vec2::new(ui.available_width() - 3.0, 46.0));
                            let resp = ui.add(btn);
                            if selected {
                                let ind = egui::Rect::from_min_max(
                                    egui::pos2(resp.rect.left() + 14.0, resp.rect.top() + 1.0),
                                    egui::pos2(resp.rect.right() - 14.0, resp.rect.top() + 3.5),
                                );
                                ui.painter()
                                    .rect_filled(ind, 2.0, Color32::from_rgb(56, 189, 248));
                            }
                            if resp.clicked() {
                                state.tab = t;
                                state.mobile_menu_open = false;
                            }
                        });
                    }
                });
            });
    } else {
        egui::Panel::bottom("kthermo_status_bar")
            .exact_size(28.0)
            .show(root_ui, |ui| {
                ui.horizontal(|ui| {
                    let warn = is_warning_text(&state.status_toast);
                    let col = if warn {
                        Color32::from_rgb(251, 146, 60)
                    } else {
                        Color32::from_rgb(110, 231, 183)
                    };
                    // The message gets the room the other items leave; hovering shows all of it.
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        ui.label(
                            RichText::new(state.lang.pick(
                                "F5:해석 | 1~4:뷰스냅 | R:리셋 | Ctrl+Z:실행취소 | CAD 드래그앤드롭 지원",
                                "F5:Solve | 1-4:View | R:Reset | Ctrl+Z:Undo | Drop STEP/STL/IGES",
                            ))
                            .size(10.5)
                            .color(Color32::from_rgb(120, 136, 160)),
                        );
                        #[cfg(not(target_os = "android"))]
                        if let Some(ref p) = state.last_exported_path.clone() {
                            if ui
                                .small_button(state.lang.pick("▣ 열기", "▣ Open"))
                                .on_hover_text(p.display().to_string())
                                .clicked()
                            {
                                if let Err(e) = open_path_in_os(p) {
                                    state.status_toast = format!("{}: {e}", state.lang.pick("파일 열기 오류", "Cannot open the file"));
                                }
                            }
                        }
                        ui.with_layout(egui::Layout::left_to_right(egui::Align::Center), |ui| {
                            let text = RichText::new(&state.status_toast).size(12.2).color(col);
                            ui.add(egui::Label::new(text).truncate());
                        });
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
                    .stroke(Stroke::new(2.0, Color32::from_rgb(56, 189, 248)))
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
                            .color(Color32::from_rgb(186, 230, 253)),
                        );
                    });
            });
    }

    if state.update_modal_open {
        draw_update_modal(&ctx, state);
    }
    draw_home_launcher_modal(&ctx, state);
    draw_cad_import_wizard_modal(&ctx, state);
    draw_help_modal(&ctx, state);

    desired_viewport_px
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
                .stroke(Stroke::new(1.2, Color32::from_rgb(56, 189, 248)))
                .corner_radius(10.0)
                .inner_margin(egui::Margin::same(12))
                .show(ui, |ui| {
                    ui.set_width(menu_w);
                    // Prominent App Version & Platform Info Header Card
                    egui::Frame::NONE
                        .fill(Color32::from_rgb(22, 32, 50))
                        .stroke(Stroke::new(1.0, Color32::from_rgb(44, 64, 96)))
                        .corner_radius(8.0)
                        .inner_margin(egui::Margin::symmetric(10, 8))
                        .show(ui, |ui| {
                            ui.horizontal(|ui| {
                                ui.label(
                                    RichText::new("🔥 KThermo")
                                        .size(14.0)
                                        .strong()
                                        .color(Color32::from_rgb(255, 168, 76)),
                                );
                                ui.label(
                                    RichText::new(format!("v{CURRENT_VERSION}"))
                                        .size(12.0)
                                        .strong()
                                        .monospace()
                                        .color(Color32::from_rgb(56, 189, 248)),
                                );
                                ui.with_layout(
                                    egui::Layout::right_to_left(egui::Align::Center),
                                    |ui| {
                                        let plat = TargetPlatform::current();
                                        ui.label(
                                            RichText::new(match state.lang {
                                                Lang::Ko => plat.label_ko(),
                                                Lang::En => plat.label_en(),
                                            })
                                            .size(10.2)
                                            .color(Color32::from_rgb(148, 163, 184)),
                                        );
                                    },
                                );
                            });
                            if let Some(ref chk) = state.update_check_result {
                                let info = if chk.update_available {
                                    format!(
                                        "{} {}",
                                        lang.pick("업데이트 가능:", "Update available:"),
                                        chk.latest.tag_name
                                    )
                                } else {
                                    lang.pick("최신 버전 사용 중", "Up to date").to_string()
                                };
                                let col = if chk.update_available {
                                    Color32::from_rgb(74, 222, 128)
                                } else {
                                    Color32::from_rgb(148, 163, 184)
                                };
                                ui.label(RichText::new(info).size(10.8).color(col));
                            }
                        });
                    ui.add_space(6.0);
                    ui.label(
                        RichText::new(lang.pick("모바일 빠른 설정", "Mobile Quick Menu"))
                            .size(12.5)
                            .strong()
                            .color(Color32::from_rgb(203, 213, 225)),
                    );
                    ui.add_space(4.0);

                    // Beginner / Expert Toggle
                    ui.columns(2, |cols| {
                        let is_beg = state.ux_level == UxLevel::Beginner;
                        if cols[0]
                            .add(
                                egui::Button::new(lang.pick("🌱 초보자", "🌱 Beginner"))
                                    .fill(if is_beg {
                                        Color32::from_rgb(38, 102, 168)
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
                                        Color32::from_rgb(38, 102, 168)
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
                            state.switch_language();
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

                    ui.columns(2, |cols| {
                        if cols[0]
                            .add(
                                egui::Button::new(lang.pick("◎ 작업 홈", "◎ Home"))
                                    .min_size(Vec2::new(cols[0].available_width() - 4.0, 34.0)),
                            )
                            .clicked()
                        {
                            state.home_launcher_open = true;
                            dismiss = true;
                        }
                        if cols[1]
                            .add(
                                egui::Button::new(lang.pick("⚡ 도우미", "⚡ Assistant"))
                                    .min_size(Vec2::new(cols[1].available_width() - 4.0, 34.0)),
                            )
                            .clicked()
                        {
                            state.assistant_open = !state.assistant_open;
                            if state.assistant_open {
                                state.tab = WorkspaceTab::Thermal3D;
                            }
                            dismiss = true;
                        }
                    });
                    ui.add_space(6.0);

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
                                    state.open_project_file(&path);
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
                                    state.save_project_file(&path);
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
                                .color(Color32::from_rgb(186, 230, 253)),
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
                            .color(Color32::from_rgb(148, 163, 184)),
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
        .stroke(Stroke::new(1.5, Color32::from_rgb(56, 189, 248)))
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
                                .color(Color32::from_rgb(226, 232, 240)),
                        );
                        ui.separator();
                        ui.label(
                            RichText::new(lang.pick(platform.label_ko(), platform.label_en()))
                                .size(12.0)
                                .color(Color32::from_rgb(148, 163, 184)),
                        );
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            let (badge_txt, badge_col) = match &state.update_status {
                                UpdateUiStatus::Idle => (
                                    lang.pick("○ 확인 대기", "○ Ready"),
                                    Color32::from_rgb(148, 163, 184),
                                ),
                                UpdateUiStatus::Checking => (
                                    lang.pick("● 확인 중...", "● Checking..."),
                                    Color32::from_rgb(56, 189, 248),
                                ),
                                UpdateUiStatus::UpToDate => (
                                    lang.pick("● 최신 버전", "● Up to date"),
                                    Color32::from_rgb(74, 222, 128),
                                ),
                                UpdateUiStatus::Available => (
                                    lang.pick("▲ 새 버전 출시", "▲ Update Available"),
                                    Color32::from_rgb(52, 211, 153),
                                ),
                                UpdateUiStatus::Downloading => (
                                    lang.pick("● 업데이트 중", "● Updating"),
                                    Color32::from_rgb(56, 189, 248),
                                ),
                                UpdateUiStatus::Installed => (
                                    lang.pick("● 설치 완료 (재시작 필요)", "● Installed (Restart)"),
                                    Color32::from_rgb(251, 191, 36),
                                ),
                                UpdateUiStatus::Error(_) => (
                                    lang.pick("▲ 오류 발생", "▲ Error"),
                                    Color32::from_rgb(248, 113, 113),
                                ),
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
                    ui.label(
                        RichText::new(&stage)
                            .size(12.0)
                            .color(Color32::from_rgb(186, 230, 253)),
                    );
                    if tot > 0 {
                        ui.label(
                            RichText::new(format!(
                                "({} / {})",
                                format_bytes(dl),
                                format_bytes(tot)
                            ))
                            .size(11.0)
                            .color(Color32::from_rgb(148, 163, 184)),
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
                            .color(Color32::from_rgb(148, 163, 184)),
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
                                .color(Color32::from_rgb(251, 191, 36)),
                        );
                    }
                });

                if let Some(ref asset) = rel.asset {
                    let sha_badge = if rel.checksum_asset.is_some() {
                        lang.pick("● SHA-256 검증 지원", "● SHA-256 checked on install")
                    } else {
                        lang.pick("● 파일 크기만 검증", "● Size check only")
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
                        .color(Color32::from_rgb(148, 163, 184)),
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
                        let needs_restart = state
                            .update_apply_report
                            .as_ref()
                            .map(|r| r.needs_restart)
                            .unwrap_or(true);
                        if needs_restart
                            && ui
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
                        let btn_text = if platform == TargetPlatform::AndroidArm64
                            && platform.supports_in_place_update()
                        {
                            lang.pick("앱 내 바로 업데이트 설치", "Update App In-Place")
                        } else if platform.supports_in_place_update() {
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
                        if platform == TargetPlatform::AndroidArm64
                            && platform.supports_in_place_update()
                        {
                            if let Some(ref a) = rel.asset {
                                if ui
                                    .add_enabled(
                                        !busy,
                                        egui::Button::new(lang.pick(
                                            "브라우저에서 APK 직접 받기",
                                            "Download APK in Browser",
                                        )),
                                    )
                                    .clicked()
                                {
                                    open_release_url = Some(a.download_url.clone());
                                }
                            }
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
                    state.status_toast = format!(
                        "{}: {e}",
                        state
                            .lang
                            .pick("브라우저 열기 실패", "Cannot open the browser")
                    );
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
                            .color(Color32::from_rgb(100, 116, 139)),
                    );
                });
            });
        });

    state.update_modal_open = open && !close_after;
}

/// Renders a crisp before/after temperature `Δ` badge (`▼ -12.4°C` in emerald green or `▲ +4.1°C` in coral).
fn draw_delta_badge_inline(ui: &mut Ui, state: &AppState) {
    if let Some((chip, why)) = state.solution_warning() {
        egui::Frame::NONE
            .fill(Color32::from_rgb(64, 40, 12))
            .stroke(Stroke::new(0.9, Color32::from_rgb(251, 191, 36)))
            .corner_radius(8.0)
            .inner_margin(egui::Margin::symmetric(5, 1))
            .show(ui, |ui| {
                ui.label(
                    RichText::new(chip)
                        .size(10.4)
                        .strong()
                        .color(Color32::from_rgb(253, 224, 71)),
                );
            })
            .response
            .on_hover_text(why);
        return;
    }
    if state.is_preview_solution {
        egui::Frame::NONE
            .fill(Color32::from_rgb(18, 46, 72))
            .stroke(Stroke::new(0.8, Color32::from_rgb(56, 189, 248)))
            .corner_radius(8.0)
            .inner_margin(egui::Margin::symmetric(5, 1))
            .show(ui, |ui| {
                ui.label(
                    RichText::new(state.lang.pick("⚡프리뷰", "⚡Live"))
                        .size(10.0)
                        .strong()
                        .color(Color32::from_rgb(125, 211, 252)),
                );
            });
    }
    if let Some((dt, is_base)) = state.active_delta_t_c() {
        let improved = dt < 0.0;
        let (bg, fg, arrow) = if improved {
            (
                Color32::from_rgb(14, 52, 34),
                Color32::from_rgb(110, 231, 183),
                "▼",
            )
        } else {
            (
                Color32::from_rgb(58, 24, 20),
                Color32::from_rgb(253, 186, 116),
                "▲",
            )
        };
        let prefix = if is_base { "📌" } else { "" };
        egui::Frame::NONE
            .fill(bg)
            .stroke(Stroke::new(0.9, fg))
            .corner_radius(8.0)
            .inner_margin(egui::Margin::symmetric(5, 1))
            .show(ui, |ui| {
                ui.label(
                    RichText::new(format!("{prefix}{arrow}{:.1}°C", dt.abs()))
                        .size(10.4)
                        .strong()
                        .monospace()
                        .color(fg),
                );
            });
    }
}

/// Goal-Driven Reverse Design Card ("몇 도 이하로 낮추고 싶으신가요?") with 3 physics-verified 1-tap candidates.
fn draw_goal_autotune_card(ui: &mut Ui, state: &mut AppState, lang: Lang) {
    egui::Frame::NONE
        .fill(Color32::from_rgb(17, 29, 46))
        .stroke(Stroke::new(1.0, Color32::from_rgb(56, 189, 248)))
        .corner_radius(7.0)
        .inner_margin(egui::Margin::symmetric(9, 7))
        .show(ui, |ui| {
            ui.horizontal_wrapped(|ui| {
                ui.label(
                    RichText::new(lang.pick(
                        "🎯 목표 온도 역설계 (자동 방열 맞춤)",
                        "🎯 Goal-Driven Auto-Tune",
                    ))
                    .strong()
                    .size(12.2)
                    .color(Color32::from_rgb(125, 211, 252)),
                );
                if let Some(ref sol) = state.solution_3d {
                    let cur_c = sol.t_max_k - 273.15;
                    let diff = cur_c - state.target_temp_goal_c;
                    let (col, txt) = if diff <= 0.0 {
                        (
                            Color32::from_rgb(110, 231, 183),
                            format!(
                                "● {} ({:.1}°C ≤ {:.0}°C)",
                                lang.pick("목표 달성", "Met"),
                                cur_c,
                                state.target_temp_goal_c
                            ),
                        )
                    } else {
                        (
                            Color32::from_rgb(252, 165, 165),
                            format!("+{diff:.1}°C {}", lang.pick("초과", "over target")),
                        )
                    };
                    ui.label(RichText::new(txt).size(10.6).strong().color(col));
                }
            });

            let is_jet_goal = (state.scene_from_preset
                && state.active_preset_3d == ThermalPreset3D::JetEngineTurbineBlade)
                || state.scene_3d.t_ambient_k > 500.0;
            let goal_range = if is_jet_goal {
                650.0..=1250.0
            } else {
                35.0..=150.0
            };
            let goal_presets: &[PresetChip] = if is_jet_goal {
                &[
                    PresetChip::new(lang.pick("980°C 고수명", "980°C Long-Life"), 980.0),
                    PresetChip::new(lang.pick("1120°C 권장", "1120°C Std"), 1120.0),
                    PresetChip::new(lang.pick("1150°C 한계", "1150°C Limit"), 1150.0),
                ]
            } else {
                &[
                    PresetChip::new(lang.pick("60°C 저온", "60°C Cool"), 60.0),
                    PresetChip::new(lang.pick("75°C 권장", "75°C Std"), 75.0),
                    PresetChip::new(lang.pick("85°C 한계", "85°C Max"), 85.0),
                ]
            };
            SmartParam::new(
                "goal_target_temp",
                lang.pick("희망 최고온도 상한", "Desired Peak Temp"),
                &mut state.target_temp_goal_c,
                goal_range,
                if is_jet_goal { 5.0 } else { 1.0 },
                if is_jet_goal { 1120.0 } else { 75.0 },
            )
            .unit(" °C", UnitDomain::TempC)
            .safe_zone(
                if is_jet_goal { 1090.0 } else { 78.0 },
                if is_jet_goal { 1150.0 } else { 95.0 },
            )
            .presets(goal_presets)
            .show(ui, lang);

            if ui
                .add(
                    egui::Button::new(
                        RichText::new(lang.pick(
                            "⚡ 목표 온도에 맞춰 방열 설계 자동 맞춤 (3가지 추천안 생성)",
                            "⚡ Auto-Design Cooling to Meet Target Temp (3 Options)",
                        ))
                        .size(11.5)
                        .strong()
                        .color(Color32::WHITE),
                    )
                    .fill(Color32::from_rgb(16, 128, 86))
                    .corner_radius(6.0)
                    .min_size(Vec2::new(ui.available_width(), 29.0)),
                )
                .clicked()
            {
                state.run_goal_driven_autotune();
            }

            if !state.autotune_candidates.is_empty() {
                ui.add_space(3.0);
                let mut pick_idx: Option<usize> = None;
                for (ci, cand) in state.autotune_candidates.iter().enumerate() {
                    egui::Frame::NONE
                        .fill(Color32::from_rgb(22, 34, 52))
                        .corner_radius(5.0)
                        .inner_margin(egui::Margin::symmetric(6, 4))
                        .show(ui, |ui| {
                            ui.horizontal_wrapped(|ui| {
                                ui.label(
                                    RichText::new(lang.pick(&cand.badge_ko, &cand.badge_en))
                                        .size(10.8)
                                        .strong()
                                        .color(Color32::from_rgb(167, 243, 208)),
                                );
                                ui.label(
                                    RichText::new(lang.pick(&cand.summary_ko, &cand.summary_en))
                                        .size(10.4)
                                        .color(Color32::from_rgb(215, 228, 244)),
                                );
                                if ui.small_button(lang.pick("적용", "Apply")).clicked() {
                                    pick_idx = Some(ci);
                                }
                            });
                        });
                }
                if let Some(idx) = pick_idx {
                    if let Some(chosen) = state.autotune_candidates.get(idx).cloned() {
                        state.apply_autotune_candidate(chosen);
                    }
                }
            }
        });
}

/// Soft, non-blocking physical common-sense guardrails that gently catch unrealistic combinations with 1-tap fixes.
fn draw_physical_guardrails_card(ui: &mut Ui, state: &mut AppState, lang: Lang) {
    let total_q: f64 = state
        .scene_3d
        .bodies
        .iter()
        .filter(|b| b.fixed_temperature_k.is_none())
        .map(|b| b.heat_power_w.max(0.0))
        .sum();
    let has_fixed_t = state
        .scene_3d
        .bodies
        .iter()
        .any(|b| b.fixed_temperature_k.is_some())
        || !state.scene_3d.face_bcs.is_empty();
    let rc_mm2 = state.scene_3d.default_contact_resistance_m2_k_w * 1e6;
    let high_air_cfd = state.scene_3d.cfd.enabled
        && state.scene_3d.cfd.fluid == FluidKind::Air
        && state.scene_3d.cfd.inlet_velocity_m_s > 11.5;

    if total_q < 0.05 && !has_fixed_t {
        egui::Frame::NONE
            .fill(Color32::from_rgb(44, 34, 14))
            .stroke(Stroke::new(0.9, Color32::from_rgb(245, 158, 11)))
            .corner_radius(6.0)
            .inner_margin(egui::Margin::symmetric(8, 5))
            .show(ui, |ui| {
                ui.horizontal_wrapped(|ui| {
                    ui.label(
                        RichText::new(lang.pick(
                            "★ 모든 부품의 발열량이 0 W여서 온도 변화가 없습니다.",
                            "★ All bodies currently have 0 W heat load.",
                        ))
                        .size(10.8)
                        .color(Color32::from_rgb(253, 224, 71)),
                    );
                    if ui
                        .small_button(lang.pick("65W 기본 발열 부여", "Set 65W Load"))
                        .clicked()
                    {
                        state.push_undo_snapshot();
                        if let Some(b) = state.scene_3d.bodies.first_mut() {
                            b.heat_power_w = 65.0;
                        }
                        state.commit_scene();
                        state.start_3d_solver_async();
                    }
                });
            });
    }

    if rc_mm2 >= 180.0 {
        egui::Frame::NONE
            .fill(Color32::from_rgb(42, 28, 18))
            .stroke(Stroke::new(0.8, Color32::from_rgb(251, 146, 60)))
            .corner_radius(6.0)
            .inner_margin(egui::Margin::symmetric(8, 4))
            .show(ui, |ui| {
                ui.horizontal_wrapped(|ui| {
                    ui.label(
                        RichText::new(format!(
                            "★ {}",
                            lang.pick(
                                "계면이 건조 맨금속 접촉 상태라 접촉 온도차가 큽니다.",
                                "High bare-metal contact resistance detected.",
                            )
                        ))
                        .size(10.6)
                        .color(Color32::from_rgb(254, 215, 170)),
                    );
                    if ui
                        .small_button(lang.pick("⚙ 서멀구리스(25) 바르기", "⚙ Apply TIM(25)"))
                        .clicked()
                    {
                        state.push_undo_snapshot();
                        state.scene_3d.default_contact_resistance_m2_k_w = 25e-6;
                        state.commit_scene();
                        state.start_3d_solver_async();
                    }
                });
            });
    } else if high_air_cfd {
        ui.label(
            RichText::new(lang.pick(
                "★ 공랭 풍속 11.5 m/s 이상은 소음과 압력강하가 매우 큽니다. 수냉 전환도 검토해 보세요.",
                "★ Air velocity >11.5 m/s causes high acoustic noise & ΔP; consider water cooling.",
            ))
            .size(10.5)
            .color(Color32::from_rgb(253, 224, 71)),
        );
    }
}

/// Actionable 1-Click Fix Prescriptions ("무엇을 얼마나 고치면 과열이 해결되는가?") shown under Marginal/Fail verdicts.
fn draw_overheat_prescriptions_card(
    ui: &mut Ui,
    state: &mut AppState,
    sol: &ThermalSolution3D,
    lang: Lang,
) {
    let cur_c = sol.t_max_k - 273.15;
    let over_goal = cur_c > state.target_temp_goal_c + 0.5;
    if sol.spec_audit.overall == AuditVerdict::Pass && !over_goal {
        return;
    }

    egui::Frame::NONE
        .fill(Color32::from_rgb(20, 28, 44))
        .stroke(Stroke::new(1.0, Color32::from_rgb(96, 165, 250)))
        .corner_radius(6.0)
        .inner_margin(egui::Margin::symmetric(8, 6))
        .show(ui, |ui| {
            ui.label(
                RichText::new(lang.pick(
                    "⚡ 원클릭 과열 해결 처방 (클릭 즉시 적용 · 예상 온도 저감량)",
                    "⚡ 1-Click Overheat Fix Prescriptions (Tap to Apply)",
                ))
                .strong()
                .size(11.6)
                .color(Color32::from_rgb(147, 197, 253)),
            );
            ui.add_space(3.0);

            let advice = state.cooling_fix_advice();
            let mut chosen = None;
            ui.horizontal_wrapped(|ui| {
                ui.spacing_mut().item_spacing = Vec2::new(5.0, 4.0);
                for (fix, delta) in &advice {
                    // A remedy that a solve shows to be useless (or harmful) is not offered.
                    if matches!(delta, Some(Ok(d)) if *d > -0.05) {
                        continue;
                    }
                    let effect = match delta {
                        None => lang.pick("계산 중…", "estimating…").to_string(),
                        Some(Ok(d)) => {
                            format!("{} {d:+.1}°C", lang.pick("예상", "Est."))
                        }
                        Some(Err(_)) => lang.pick("예측 불가", "no estimate").to_string(),
                    };
                    let label = format!("{} ({effect})", fix.label(lang == Lang::Ko));
                    if ui
                        .small_button(label)
                        .on_hover_text(lang.pick(
                            "현재 조건과 변경 후를 각각 정상상태 3D 해석한 최고온도 차이입니다.",
                            "Peak-temperature difference between two steady 3D solves (now vs. changed).",
                        ))
                        .clicked()
                    {
                        chosen = Some(*fix);
                    }
                }

                // Prescription 5: Full Goal-Driven Auto-Tune
                if ui
                    .add(
                        egui::Button::new(
                            RichText::new(format!(
                                "⚡ {:.0}°C {}",
                                state.target_temp_goal_c,
                                lang.pick("이하로 자동 역설계", "Auto-Tune")
                            ))
                            .size(10.8)
                            .strong()
                            .color(Color32::WHITE),
                        )
                        .fill(Color32::from_rgb(16, 128, 86))
                        .small(),
                    )
                    .clicked()
                {
                    state.run_goal_driven_autotune();
                }
            });

            if let Some(fix) = chosen {
                state.apply_cooling_fix(fix);
            }
        });
    ui.add_space(4.0);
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
        // v0.8.0 / v1.2.0 Pinned Live Thermal Verdict + Live ΔT Badge + Async Progress/Run Strip
        if let Some(ref job) = state.active_job {
            let pct = job.progress_pct.load(Ordering::Relaxed);
            let stage = job.stage_text.lock().map(|s| s.clone()).unwrap_or_default();
            let elapsed = job.started_at.elapsed().as_secs_f32();
            let mut cancel_clicked = false;
            egui::Frame::NONE
                .fill(Color32::from_rgb(20, 32, 52))
                .stroke(Stroke::new(1.0, Color32::from_rgb(56, 189, 248)))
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
                            .color(Color32::from_rgb(125, 211, 252)),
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
                            .animate(false),
                    );
                });
            if cancel_clicked {
                state.cancel_active_job();
            }
        } else {
            let mut pin_clicked = false;
            let mut clear_pin = false;
            egui::Frame::NONE
                .fill(Color32::from_rgb(22, 28, 40))
                .stroke(Stroke::new(1.0, Color32::from_rgb(46, 58, 82)))
                .corner_radius(6.0)
                .inner_margin(egui::Margin::symmetric(8, 5))
                .show(ui, |ui| {
                    ui.horizontal_wrapped(|ui| {
                        ui.spacing_mut().item_spacing.x = 5.0;
                        if let Some(ref sol) = state.solution_3d {
                            let (badge_col, badge_txt) = match sol.spec_audit.overall {
                                AuditVerdict::Pass => (Color32::from_rgb(74, 222, 128), "● PASS"),
                                AuditVerdict::Marginal => {
                                    (Color32::from_rgb(251, 191, 36), "▲ MARGINAL")
                                }
                                AuditVerdict::Fail => (Color32::from_rgb(248, 113, 113), "× FAIL"),
                            };
                            if state.solution_warning().is_none() {
                                ui.label(
                                    RichText::new(badge_txt)
                                        .size(11.2)
                                        .strong()
                                        .color(badge_col),
                                );
                            }
                            let rth_txt = sol
                                .r_theta_ja_k_w
                                .map(|r| format!("{r:.2}"))
                                .unwrap_or_else(|| "-".into());
                            ui.label(
                                RichText::new(format!(
                                    "{:.1}°C · Rθ {rth_txt}",
                                    sol.t_max_k - 273.15
                                ))
                                .size(11.4)
                                .monospace()
                                .color(Color32::from_rgb(226, 232, 240)),
                            );
                        }
                        draw_delta_badge_inline(ui, state);

                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            if ui
                                .add(
                                    egui::Button::new(
                                        RichText::new(lang.pick("▶ 해석", "▶ Solve"))
                                            .size(11.2)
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
                                state.capture_delta_reference();
                                state.start_3d_solver_async();
                            }
                            let has_pin = state.cae.baseline_solution.is_some();
                            let pin_resp = ui
                                .add(
                                    egui::Button::new(
                                        RichText::new("📌").size(11.0).color(if has_pin {
                                            Color32::from_rgb(125, 211, 252)
                                        } else {
                                            Color32::from_rgb(160, 175, 198)
                                        }),
                                    )
                                    .fill(if has_pin {
                                        Color32::from_rgb(24, 52, 84)
                                    } else {
                                        Color32::from_rgb(30, 38, 54)
                                    })
                                    .small(),
                                )
                                .on_hover_text(lang.pick(
                                    "현재 온도를 비교 기준(📌 Base A)으로 고정 (우클릭: 기준 해제)",
                                    "Pin current solution as Baseline A for live ΔT comparison (Right-click: clear)",
                                ));
                            if pin_resp.clicked() {
                                pin_clicked = true;
                            }
                            if pin_resp.secondary_clicked() {
                                clear_pin = true;
                            }
                        });
                    });
                });
            if pin_clicked {
                state.pin_current_as_baseline();
            }
            if clear_pin {
                state.cae.baseline_solution = None;
                state.cae.ab_diff = None;
            }
        }

        ui.add_space(4.0);
        // Adaptive workflow navigation bar: 3 steps for Beginner, 4 steps for Expert
        if state.ux_level == UxLevel::Beginner {
            if state.sidebar_3d_tab == Sidebar3DTab::Verify {
                state.sidebar_3d_tab = Sidebar3DTab::Analysis;
            }
            ui.columns(3, |cols| {
                for (ci, (st_tab, ko, en)) in [
                    (Sidebar3DTab::Geometry, "1. 모델", "1. Model"),
                    (Sidebar3DTab::Boundary, "2. 열·냉각", "2. Heat/Cool"),
                    (Sidebar3DTab::Analysis, "3. 결과·해결", "3. Results"),
                ]
                .into_iter()
                .enumerate()
                {
                    let active = state.sidebar_3d_tab == st_tab;
                    let btn = egui::Button::new(
                        RichText::new(lang.pick(ko, en))
                            .size(11.5)
                            .strong()
                            .color(if active {
                                Color32::WHITE
                            } else {
                                Color32::from_rgb(175, 190, 212)
                            }),
                    )
                    .fill(if active {
                        Color32::from_rgb(38, 102, 168)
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
        } else {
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
                    let btn = egui::Button::new(
                        RichText::new(lang.pick(ko, en))
                            .size(11.5)
                            .strong()
                            .color(if active {
                                Color32::WHITE
                            } else {
                                Color32::from_rgb(175, 190, 212)
                            }),
                    )
                    .fill(if active {
                        Color32::from_rgb(38, 102, 168)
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
        }
        ui.add_space(4.0);
        ui.separator();

        let mut need_solve = false;
        let mut smart_ch = SmartChange::default();
        ScrollArea::vertical().show(ui, |ui| {
                    if state.sidebar_3d_tab == Sidebar3DTab::Geometry {
                    // Step 1: 1-Click Presets & File / Kreate Import
                    ui.horizontal_wrapped(|ui| {
                        ui.heading(lang.pick("1. 형상 및 시나리오 선택", "1. Geometry & Preset"));
                        draw_help_button(
                            ui,
                            &mut state.active_help_topic,
                            HelpTopic::CadImport,
                            lang,
                        );
                    });
                    ui.horizontal_wrapped(|ui| {
                        if ui
                            .small_button(lang.pick("◎ 시나리오 홈", "◎ Home"))
                            .clicked()
                        {
                            state.home_launcher_open = true;
                        }
                        if ui
                            .small_button(lang.pick("↺ 초기 리셋", "↺ Reset"))
                            .on_hover_text(lang.pick(
                                "현재 시나리오를 기본값으로 되돌립니다",
                                "Reset active preset to defaults",
                            ))
                            .clicked()
                        {
                            let p = state.active_preset_3d;
                            if p == ThermalPreset3D::CpuFinnedHeatsink {
                                state.commit_scene();
                                let before = state.heatsink_params.clone();
                                state.heatsink_params = HeatsinkParams::default();
                                state.select_3d_preset(p);
                                if let Some(prev) = state.undo_stack.last_mut() {
                                    prev.heatsink_params = before;
                                }
                            } else {
                                state.select_3d_preset(p);
                            }
                        }
                    });
                    if state.has_autosave && state.undo_stack.is_empty() && autosave_path().exists() {
                        egui::Frame::NONE
                            .fill(Color32::from_rgb(16, 34, 28))
                            .stroke(Stroke::new(0.8, Color32::from_rgb(52, 211, 153)))
                            .corner_radius(6.0)
                            .inner_margin(egui::Margin::symmetric(8, 5))
                            .show(ui, |ui| {
                                ui.horizontal_wrapped(|ui| {
                                    ui.label(
                                        RichText::new(lang.pick(
                                            "● 자동저장 복원 가능",
                                            "● Autosave available",
                                        ))
                                        .size(11.0)
                                        .color(Color32::from_rgb(110, 231, 183)),
                                    );
                                    if ui
                                        .small_button(lang.pick(
                                            "↺ 이전 자동저장 이어서 작업",
                                            "↺ Resume Session",
                                        ))
                                        .clicked()
                                    {
                                        state.restore_autosave();
                                    }
                                });
                            });
                        ui.add_space(3.0);
                    }
                    // `None` while the scene is the user's own model, so that picking the preset
                    // that was active before still counts as a change.
                    let mut chosen_preset =
                        state.scene_from_preset.then_some(state.active_preset_3d);
                    egui::ComboBox::from_id_salt("preset_3d_combo")
                        .width(ui.available_width() - 8.0)
                        .selected_text(match chosen_preset {
                            Some(p) => lang.pick(p.label_ko(), p.label_en()).to_string(),
                            None => format!(
                                "{}: {}",
                                lang.pick("사용자 모델", "My model"),
                                state.scene_3d.title
                            ),
                        })
                        .show_ui(ui, |ui| {
                            for p in ThermalPreset3D::ALL {
                                if ui
                                    .selectable_value(
                                        &mut chosen_preset,
                                        Some(p),
                                        lang.pick(p.label_ko(), p.label_en()),
                                    )
                                    .on_hover_text(lang.pick(p.summary_ko(), p.summary_en()))
                                    .changed()
                                {
                                    state.select_3d_preset(p);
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
                            state.pull_from_kreate_and_solve(true);
                        }

                        #[cfg(not(target_os = "android"))]
                        if ui
                            .button(lang.pick(
                                "📂 .kreate / STEP / STL 열기",
                                "📂 Open .kreate / CAD",
                            ))
                            .on_hover_text(lang.pick(
                                "Kreate 네이티브(.kreate), glTF/GLB, 3MF, PLY, FBX, ISO STEP, IGES, STL, OBJ 어셈블리를 직접 불러옵니다",
                                "Imports native .kreate, glTF/GLB, 3MF, PLY, FBX, STEP, IGES, STL, or OBJ assemblies",
                            ))
                            .clicked()
                        {
                            if let Some(path) = rfd::FileDialog::new()
                                .add_filter(
                                    "Kreate / CAD / 3D Mesh",
                                    CAD_EXTENSIONS,
                                )
                                .pick_file()
                            {
                                state.load_mesh_file(&path);
                            }
                        }

                        #[cfg(target_os = "android")]
                        if ui
                            .button(lang.pick(
                                "📂 .kreate / STEP / STL 열기",
                                "📂 Open .kreate / CAD",
                            ))
                            .clicked()
                        {
                            if !crate::android_bridge::request_open_mesh_file() {
                                state.status_toast =
                                    state.lang.pick("Android 파일 피커를 열 수 없습니다.", "Cannot open the Android file picker.").into();
                            }
                        }

                        egui::ComboBox::from_id_salt("cad_unit_combo")
                            .width(90.0)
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
                                                format!("{}: {}", state.lang.pick("GLB 내보내기 완료", "GLB exported"), path.display());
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
                            && state.current_solution().is_some()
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
                            if let Some(ref sol) = state.current_solution() {
                                if let Some(path) = rfd::FileDialog::new()
                                    .set_file_name("kthermo_results.csv")
                                    .add_filter("CSV", &["csv"])
                                    .save_file()
                                {
                                    match export_thermal_csv(&path, &state.scene_3d, sol) {
                                        Ok(()) => {
                                            state.last_exported_path = Some(path.clone());
                                            state.status_toast =
                                                format!("{}: {}", state.lang.pick("CSV 보고서 저장 완료", "CSV report saved"), path.display());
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
                                    Color32::from_rgb(100, 116, 139)
                                } else {
                                    Color32::from_rgb(56, 189, 248)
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
                                    Color32::from_rgb(226, 232, 240)
                                };
                                ui.horizontal_wrapped(|ui| {
                                    ui.label(RichText::new(&body.name).strong().color(name_col));
                                    ui.label(
                                        RichText::new(body.material.display_name(lang == Lang::Ko))
                                            .size(10.2)
                                            .color(Color32::from_rgb(148, 163, 184)),
                                    );
                                    if let Some(tc) = body_t_max.get(bi).copied().flatten() {
                                        ui.label(
                                            RichText::new(format!("{tc:.1}°C"))
                                                .size(11.2)
                                                .strong()
                                                .monospace()
                                                .color(Color32::from_rgb(253, 186, 116)),
                                        );
                                    }
                                });
                            });
                            if body.fixed_temperature_k.is_none() && body.heat_power_w > 0.0 {
                                let id_str = format!("geom_body_q_{bi}");
                                let ch = SmartParam::new(
                                    &id_str,
                                    lang.pick("발열량 Q", "Heat Power Q"),
                                    &mut body.heat_power_w,
                                    0.0..=300.0,
                                    1.0,
                                    65.0,
                                )
                                .unit(" W", UnitDomain::PowerW)
                                .safe_zone(95.0, 180.0)
                                .show(ui, lang);
                                smart_ch.merge(ch);
                            }
                        });
                    }
                    ui.add_space(4.0);
                    ui.label(
                        RichText::new(lang.pick(
                            "💡 팁: 3D 화면에서 부품을 직접 클릭하면 재질·발열량을 바로 조절할 수 있으며, .kreate/STEP/STL 드래그앤드롭을 지원합니다.",
                            "Tip: Click any 3D part directly in the viewport to edit its material & power in-place, or drag & drop .kreate/STEP/STL files.",
                        ))
                        .size(10.8)
                        .color(Color32::from_rgb(148, 163, 184)),
                    );
                    } // end Sidebar3DTab::Geometry

                    if state.sidebar_3d_tab == Sidebar3DTab::Boundary {
                    // Step 2: Goal-Driven Auto-Tune + White-Box Beginner vs Expert Thermal Controls
                    ui.heading(lang.pick(
                        "2. 발열량 · 냉각 환경 설정",
                        "2. Heat Load & Cooling Conditions",
                    ));

                    // Goal-Driven Reverse Design Card ("몇 도 이하로 낮추고 싶으신가요?")
                    draw_goal_autotune_card(ui, state, lang);
                    ui.add_space(5.0);

                    let mut amb_c = state.scene_3d.t_ambient_k - 273.15;
                    let is_jet = (state.scene_from_preset
                        && state.active_preset_3d == ThermalPreset3D::JetEngineTurbineBlade)
                        || amb_c > 140.0;
                    let amb_range = if is_jet {
                        -40.0..=1600.0
                    } else {
                        -20.0..=140.0
                    };
                    let amb_presets: &[PresetChip] = if is_jet {
                        &[
                            PresetChip::new("900°C", 900.0),
                            PresetChip::new("1250°C", 1250.0),
                            PresetChip::new("1450°C", 1450.0),
                        ]
                    } else {
                        &[
                            PresetChip::new(lang.pick("25°C 실내", "25°C Room"), 25.0),
                            PresetChip::new(lang.pick("40°C 하절기", "40°C Hot"), 40.0),
                            PresetChip::new(lang.pick("65°C 밀폐함", "65°C Encl"), 65.0),
                        ]
                    };
                    let amb_ch = SmartParam::new(
                        "amb_temp_3d",
                        lang.pick("주변 유체 온도", "Ambient Fluid Temp"),
                        &mut amb_c,
                        amb_range,
                        1.0,
                        if is_jet { 1250.0 } else { 25.0 },
                    )
                    .unit(" °C", UnitDomain::TempC)
                    .safe_zone(if is_jet { 1200.0 } else { 42.0 }, if is_jet { 1420.0 } else { 70.0 })
                    .presets(amb_presets)
                    .show(ui, lang);
                    if amb_ch.any() {
                        state.scene_3d.t_ambient_k = amb_c + 273.15;
                        state.heatsink_params.t_ambient_k = state.scene_3d.t_ambient_k;
                        smart_ch.merge(amb_ch);
                    }

                    if state.ux_level == UxLevel::Beginner {
                        // Primary heat source ergonomic SmartParam
                        if let Some(src) = state
                            .scene_3d
                            .bodies
                            .iter_mut()
                            .find(|b| b.heat_power_w > 0.0 && b.fixed_temperature_k.is_none())
                        {
                            ui.add_space(3.0);
                            let lbl = format!(
                                "{} {}",
                                src.name,
                                lang.pick("발열량", "Heat Load")
                            );
                            let q_ch = SmartParam::new(
                                "beg_primary_q",
                                &lbl,
                                &mut src.heat_power_w,
                                1.0..=300.0,
                                1.0,
                                65.0,
                            )
                            .unit(" W", UnitDomain::PowerW)
                            .safe_zone(95.0, 180.0)
                            .presets(&[
                                PresetChip::new(lang.pick("15W 저전력", "15W Low"), 15.0),
                                PresetChip::new(lang.pick("65W 표준", "65W Std"), 65.0),
                                PresetChip::new(lang.pick("125W 고성능", "125W High"), 125.0),
                                PresetChip::new(lang.pick("220W 서버", "220W Server"), 220.0),
                            ])
                            .show(ui, lang);
                            if q_ch.any() {
                                state.heatsink_params.heat_load_w = src.heat_power_w;
                                smart_ch.merge(q_ch);
                            }
                        }

                        // White-Box Real-World Physical Translators Card
                        ui.add_space(5.0);
                        egui::Frame::group(ui.style()).show(ui, |ui| {
                            ui.horizontal(|ui| {
                                ui.label(
                                    RichText::new(lang.pick(
                                        "◎ 현실 환경 설정 (화이트박스 물리 자동 매핑)",
                                        "◎ Real-World Setup (White-Box Physics)",
                                    ))
                                    .strong()
                                    .size(11.6)
                                    .color(Color32::from_rgb(186, 230, 253)),
                                );
                                ui.with_layout(
                                    egui::Layout::right_to_left(egui::Align::Center),
                                    |ui| {
                                        if ui
                                            .small_button(lang.pick("🔬 전문가 수치 →", "🔬 Expert →"))
                                            .on_hover_text(lang.pick(
                                                "동일 물리값 그대로 전문가 미세조절 모드로 전환합니다",
                                                "Switch to Expert mode with the exact mapped physical parameters",
                                            ))
                                            .clicked()
                                        {
                                            state.ux_level = UxLevel::Expert;
                                        }
                                    },
                                );
                            });

                            // 1. Cooling Environment -> h_conv
                            ui.horizontal_wrapped(|ui| {
                                ui.label(
                                    RichText::new(lang.pick("냉각 방식:", "Cooling:"))
                                        .size(11.2)
                                        .strong(),
                                );
                                ui.label(
                                    RichText::new(format!(
                                        "= {:.1} W/m²K",
                                        state.scene_3d.h_conv_w_m2_k
                                    ))
                                    .size(10.2)
                                    .monospace()
                                    .color(Color32::from_rgb(125, 211, 252)),
                                );
                                draw_help_button(
                                    ui,
                                    &mut state.active_help_topic,
                                    HelpTopic::ConvectionH,
                                    lang,
                                );
                            });
                            egui::ComboBox::from_id_salt("beginner_cool_env")
                                .width(ui.available_width() - 6.0)
                                .selected_text(state.cooling_preset.label(lang))
                                .show_ui(ui, |ui| {
                                    for cp in CoolingEnvironmentPreset::ALL {
                                        let row_lbl = format!(
                                            "{}  [{}]",
                                            cp.label(lang),
                                            cp.whitebox_badge()
                                        );
                                        if ui
                                            .selectable_value(
                                                &mut state.cooling_preset,
                                                cp,
                                                row_lbl,
                                            )
                                            .changed()
                                        {
                                            state.scene_3d.h_conv_w_m2_k = cp.effective_h();
                                            if state.scene_3d.cfd.enabled {
                                                state.scene_3d.cfd.fluid =
                                                    if cp == CoolingEnvironmentPreset::LiquidWaterJacket
                                                    {
                                                        FluidKind::Water
                                                    } else {
                                                        FluidKind::Air
                                                    };
                                                state.scene_3d.cfd.inlet_velocity_m_s = match cp {
                                                    CoolingEnvironmentPreset::NaturalStillAir => 0.3,
                                                    CoolingEnvironmentPreset::QuietFan => 1.2,
                                                    CoolingEnvironmentPreset::StandardCoolingFan => 2.8,
                                                    CoolingEnvironmentPreset::HighSpeedServerFan => 6.5,
                                                    CoolingEnvironmentPreset::LiquidWaterJacket => 1.0,
                                                };
                                            }
                                            need_solve = true;
                                        }
                                    }
                                });

                            // 2. Contact Condition -> R''_c
                            let cur_rc_mm2 =
                                state.scene_3d.default_contact_resistance_m2_k_w * 1e6;
                            let mut contact_p = ContactConditionPreset::from_rc_mm2(cur_rc_mm2);
                            ui.add_space(3.0);
                            ui.horizontal_wrapped(|ui| {
                                ui.label(
                                    RichText::new(lang.pick("부품 접촉:", "Contact:"))
                                        .size(11.2)
                                        .strong(),
                                );
                                ui.label(
                                    RichText::new(format!("= R''_c {cur_rc_mm2:.0} mm²K/W"))
                                        .size(10.2)
                                        .monospace()
                                        .color(Color32::from_rgb(125, 211, 252)),
                                );
                                draw_help_button(
                                    ui,
                                    &mut state.active_help_topic,
                                    HelpTopic::ContactTim,
                                    lang,
                                );
                            });
                            egui::ComboBox::from_id_salt("beginner_contact_cond")
                                .width(ui.available_width() - 6.0)
                                .selected_text(contact_p.label(lang))
                                .show_ui(ui, |ui| {
                                    for cp in ContactConditionPreset::ALL {
                                        let row_lbl = format!(
                                            "{}  [{}]",
                                            cp.label(lang),
                                            cp.whitebox_badge()
                                        );
                                        if ui
                                            .selectable_value(&mut contact_p, cp, row_lbl)
                                            .changed()
                                        {
                                            state.scene_3d.default_contact_resistance_m2_k_w =
                                                cp.rc_mm2_k_w() * 1e-6;
                                            need_solve = true;
                                        }
                                    }
                                });

                            // 3. Surface Finish -> T^4 Radiation & Emissivity
                            ui.add_space(3.0);
                            ui.horizontal_wrapped(|ui| {
                                ui.label(
                                    RichText::new(lang.pick("표면 마감:", "Surface:"))
                                        .size(11.2)
                                        .strong(),
                                );
                                ui.label(
                                    RichText::new(format!(
                                        "= {}",
                                        SurfaceFinishPreset::of_scene(&state.scene_3d)
                                            .map_or("ε(material) · T⁴ ON", |f| f.whitebox_badge())
                                    ))
                                    .size(10.2)
                                    .monospace()
                                    .color(Color32::from_rgb(125, 211, 252)),
                                );
                                draw_help_button(
                                    ui,
                                    &mut state.active_help_topic,
                                    HelpTopic::SurfaceRadiation,
                                    lang,
                                );
                            });
                            let finish = SurfaceFinishPreset::of_scene(&state.scene_3d);
                            egui::ComboBox::from_id_salt("beginner_surf_finish")
                                .width(ui.available_width() - 6.0)
                                .selected_text(finish.map_or(
                                    lang.pick("재질별 기본 방사율", "Material defaults"),
                                    |f| f.label(lang),
                                ))
                                .show_ui(ui, |ui| {
                                    for sf in SurfaceFinishPreset::ALL {
                                        let row_lbl = format!(
                                            "{}  [{}]",
                                            sf.label(lang),
                                            sf.whitebox_badge()
                                        );
                                        if ui
                                            .selectable_label(finish == Some(sf), row_lbl)
                                            .clicked()
                                        {
                                            sf.apply_to(&mut state.scene_3d);
                                            need_solve = true;
                                        }
                                    }
                                });

                            // 4. Solver Accuracy vs Speed -> grid_resolution
                            ui.add_space(3.0);
                            let cur_acc =
                                SolverAccuracyPreset::from_grid_res(state.scene_3d.grid_resolution);
                            ui.horizontal_wrapped(|ui| {
                                ui.label(
                                    RichText::new(lang.pick("해석 정밀도:", "Accuracy:"))
                                        .size(11.2)
                                        .strong(),
                                );
                                ui.label(
                                    RichText::new(format!(
                                        "= {}³ FVM",
                                        state.scene_3d.grid_resolution
                                    ))
                                    .size(10.2)
                                    .monospace()
                                    .color(Color32::from_rgb(125, 211, 252)),
                                );
                            });
                            ui.horizontal_wrapped(|ui| {
                                for ap in SolverAccuracyPreset::ALL {
                                    let active = cur_acc == ap;
                                    if ui
                                        .selectable_label(active, ap.label(lang))
                                        .on_hover_text(ap.whitebox_badge())
                                        .clicked()
                                        && !active
                                    {
                                        state.scene_3d.grid_resolution = ap.grid_resolution();
                                        need_solve = true;
                                    }
                                }
                            });
                        });

                        // Parametric Heatsink Quick Designer when CPU Heatsink preset is active
                        if state.is_parametric_heatsink() {
                            ui.add_space(6.0);
                            egui::Frame::group(ui.style()).show(ui, |ui| {
                                ui.label(
                                    RichText::new(lang.pick(
                                        "🛠 방열판 형상 마법사 (드래그 시 실시간 3D 반영 · Kreate 연동)",
                                        "🛠 Parametric Heatsink Wizard (Live 3D Preview · Kreate Sync)",
                                    ))
                                    .strong(),
                                );
                                let mut hs_smart = SmartChange::default();
                                let mut rebuild_discrete = false;

                                let fc_ch = SmartUsizeParam::new(
                                    "hs_fin_count",
                                    lang.pick("방열핀 개수", "Fin Count"),
                                    &mut state.heatsink_params.fin_count,
                                    3..=28,
                                    1,
                                    11,
                                )
                                .presets(&[("7", 7), ("12", 12), ("18", 18), ("24", 24)])
                                .show(ui, lang);
                                hs_smart.merge(fc_ch);

                                let mut fh_mm = state.heatsink_params.fin_height_m * 1e3;
                                let fh_ch = SmartParam::new(
                                    "hs_fin_h_mm",
                                    lang.pick("핀 높이", "Fin Height"),
                                    &mut fh_mm,
                                    10.0..=65.0,
                                    1.0,
                                    28.0,
                                )
                                .unit(" mm", UnitDomain::LengthMm)
                                .presets(&[
                                    PresetChip::new(lang.pick("18mm 슬림", "18mm Slim"), 18.0),
                                    PresetChip::new(lang.pick("30mm 표준", "30mm Std"), 30.0),
                                    PresetChip::new(lang.pick("48mm 고성능", "48mm Tall"), 48.0),
                                ])
                                .show(ui, lang);
                                if fh_ch.any() {
                                    state.heatsink_params.fin_height_m = fh_mm * 1e-3;
                                    hs_smart.merge(fh_ch);
                                }

                                ui.horizontal(|ui| {
                                    ui.label(lang.pick("방열판 재질:", "Material:"));
                                    if ui
                                        .selectable_value(
                                            &mut state.heatsink_params.material,
                                            SolidMaterialId::Aluminum6063,
                                            lang.pick("알루미늄 6063 (k=201)", "Aluminum"),
                                        )
                                        .changed()
                                    {
                                        rebuild_discrete = true;
                                    }
                                    if ui
                                        .selectable_value(
                                            &mut state.heatsink_params.material,
                                            SolidMaterialId::CopperC10200,
                                            lang.pick("무산소 구리 (k=398)", "Copper"),
                                        )
                                        .changed()
                                    {
                                        rebuild_discrete = true;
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
                                        rebuild_discrete = true;
                                    }
                                    if ui
                                        .button(lang.pick(
                                            "🔁 3D 폐루프 최적화",
                                            "🔁 3D Closed-Loop Opt",
                                        ))
                                        .on_hover_text(lang.pick(
                                            "실제 3D FVM(+CFD) 반복 해석으로 목표 온도 이내 최소 질량 방열판을 탐색하고, Kreate 연결 시 자동 동기화합니다",
                                            "Runs iterative 3D FVM+CFD search targeting goal temp and syncs to Kreate if live",
                                        ))
                                        .clicked()
                                    {
                                        state.start_closed_loop_async();
                                    }
                                    if ui
                                        .button(lang.pick(
                                            "🚀 Kreate로 생성",
                                            "🚀 Push to Kreate",
                                        ))
                                        .clicked()
                                    {
                                        if let Some(ep) = discover_kreate() {
                                            match push_heatsink_to_kreate(
                                                &ep,
                                                &state.heatsink_params,
                                            ) {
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

                                if hs_smart.any() || rebuild_discrete {
                                    state.scene_3d = rebuild_heatsink_scene(
                                        &state.scene_3d,
                                        &state.heatsink_params,
                                    );
                                    state.sync_hidden_bodies_len();
                                    if hs_smart.committed || rebuild_discrete {
                                        let (mn, mx) = state.scene_3d.bounds();
                                        state.camera.fit_bounds(mn, mx);
                                    }
                                    if hs_smart.any() {
                                        smart_ch.merge(hs_smart);
                                    } else {
                                        need_solve = true;
                                    }
                                }
                            });
                        }
                    } else {
                        // Expert Mode Controls (100% full solver fidelity + ergonomic SmartParam controls)
                        let h_ch = SmartParam::new(
                            "exp_h_conv",
                            lang.pick("대류 열전달계수 h", "Convection h_conv"),
                            &mut state.scene_3d.h_conv_w_m2_k,
                            2.0..=3000.0,
                            2.0,
                            52.0,
                        )
                        .logarithmic(true)
                        .unit(" W/m²K", UnitDomain::ConvectionH)
                        .presets(&[
                            PresetChip::new(lang.pick("8.5 자연", "8.5 Nat"), 8.5),
                            PresetChip::new(lang.pick("52 공랭팬", "52 Fan"), 52.0),
                            PresetChip::new(lang.pick("115 강풍", "115 Blow"), 115.0),
                            PresetChip::new(lang.pick("1850 수냉", "1850 H2O"), 1850.0),
                        ])
                        .show(ui, lang);
                        smart_ch.merge(h_ch);

                        let gr_ch = SmartUsizeParam::new(
                            "exp_grid_res",
                            lang.pick("FVM 격자 해상도", "FVM Grid Resolution"),
                            &mut state.scene_3d.grid_resolution,
                            16..=104,
                            2,
                            30,
                        )
                        .presets(&[("22³", 22), ("32³", 32), ("48³", 48), ("64³", 64)])
                        .show(ui, lang);
                        smart_ch.merge(gr_ch);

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

                        // Steady vs transient
                        let mut is_transient = state.scene_3d.transient_duration_s > 0.0;
                        if ui
                            .checkbox(
                                &mut is_transient,
                                lang.pick(
                                    "과도 열해석 (SDIRK2 시간적분)",
                                    "Transient Analysis (SDIRK2)",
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
                                    if draw_categorized_material_combo(
                                        ui,
                                        ("body_mat", bi),
                                        168.0,
                                        &mut body.material,
                                        true,
                                        lang,
                                    ) {
                                        if body.material == SolidMaterialId::Custom {
                                            if body.custom_material.is_none() {
                                                body.custom_material = Some(SolidMaterial::preset(
                                                    SolidMaterialId::Aluminum6063,
                                                ));
                                            }
                                        } else {
                                            body.custom_material = None;
                                        }
                                        need_solve = true;
                                    }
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
                                                "{} k_xy={:.1} / k_z={:.1} W/(m·K)",
                                                lang.pick("이방성", "Anisotropic"),
                                                eff.k_300_w_m_k,
                                                eff.k_300_w_m_k * eff.anisotropy_z_ratio
                                            ))
                                            .size(10.5)
                                            .color(Color32::from_rgb(148, 163, 184)),
                                        );
                                    }
                                }
                                if let Some(ref mut tf) = body.fixed_temperature_k {
                                    let mut tc = *tf - 273.15;
                                    let id_s = format!("exp_dirichlet_{bi}");
                                    let d_ch = SmartParam::new(
                                        &id_s,
                                        "Dirichlet T",
                                        &mut tc,
                                        -40.0..=800.0,
                                        1.0,
                                        25.0,
                                    )
                                    .unit(" °C", UnitDomain::TempC)
                                    .show(ui, lang);
                                    if d_ch.any() {
                                        *tf = tc + 273.15;
                                        smart_ch.merge(d_ch);
                                    }
                                } else {
                                    let id_s = format!("exp_body_q_{bi}");
                                    let q_ch = SmartParam::new(
                                        &id_s,
                                        "Q",
                                        &mut body.heat_power_w,
                                        0.0..=300.0,
                                        1.0,
                                        0.0,
                                    )
                                    .unit(" W", UnitDomain::PowerW)
                                    .safe_zone(100.0, 200.0)
                                    .show(ui, lang);
                                    smart_ch.merge(q_ch);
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

                    // --- v0.2.0: Conjugate 1D/3D Channel CFD & Contact Resistance (TIM) / Face BCs ---
                    let mut draw_cfd_and_face_bcs = |ui: &mut Ui| {
                    egui::Frame::group(ui.style()).show(ui, |ui| {
                        let mut cfd_on = state.scene_3d.cfd.enabled;
                        ui.horizontal(|ui| {
                            if ui
                                .checkbox(
                                    &mut cfd_on,
                                    RichText::new(lang.pick(
                                        "🌀 간이 CFD 채널 유동·압력강하 연동",
                                        "🌀 Conjugate Channel CFD & ΔP",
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
                            draw_help_button(
                                ui,
                                &mut state.active_help_topic,
                                HelpTopic::PressureDrop,
                                lang,
                            );
                        });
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
                            let u_ch = SmartParam::new(
                                "cfd_inlet_u",
                                lang.pick("입구 유속", "Inlet Velocity"),
                                &mut state.scene_3d.cfd.inlet_velocity_m_s,
                                0.2..=15.0,
                                0.2,
                                2.8,
                            )
                            .unit(" m/s", UnitDomain::VelocityMs)
                            .safe_zone(5.5, 10.5)
                            .presets(&[
                                PresetChip::new("1.2 m/s", 1.2),
                                PresetChip::new("2.8 m/s", 2.8),
                                PresetChip::new("6.5 m/s", 6.5),
                            ])
                            .show(ui, lang);
                            smart_ch.merge(u_ch);

                            let mut clr_mm = state.scene_3d.cfd.duct_clearance_m * 1e3;
                            let clr_ch = SmartParam::new(
                                "cfd_gap_mm",
                                lang.pick("덕트 간극", "Shroud Gap"),
                                &mut clr_mm,
                                1.0..=20.0,
                                0.5,
                                3.0,
                            )
                            .unit(" mm", UnitDomain::LengthMm)
                            .show(ui, lang);
                            if clr_ch.any() {
                                state.scene_3d.cfd.duct_clearance_m = clr_mm * 1e-3;
                                smart_ch.merge(clr_ch);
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
                        let rc_ch = SmartParam::new(
                            "tim_rc_mm2",
                            lang.pick("계면 접촉열저항 R''_c", "Contact R''_c"),
                            &mut rc_mm2,
                            0.0..=500.0,
                            5.0,
                            25.0,
                        )
                        .unit(" mm²K/W", UnitDomain::ContactResMm2)
                        .safe_zone(45.0, 140.0)
                        .presets(&[
                            PresetChip::new(lang.pick("납땜(3)", "Solder(3)"), 3.0),
                            PresetChip::new(lang.pick("구리스(25)", "TIM(25)"), 25.0),
                            PresetChip::new(lang.pick("패드(120)", "Pad(120)"), 120.0),
                            PresetChip::new(lang.pick("건조(250)", "Dry(250)"), 250.0),
                        ])
                        .show(ui, lang);
                        if rc_ch.any() {
                            state.scene_3d.default_contact_resistance_m2_k_w = rc_mm2 * 1e-6;
                            smart_ch.merge(rc_ch);
                        }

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
                                    FaceBoundaryKind::Adiabatic => lang.pick("단열", "Adiabatic").into(),
                                };
                                ui.monospace(format!(
                                    "{} · {}",
                                    lang.pick(bc.side.label_ko(), bc.side.label_en()),
                                    desc
                                ));
                                if ui.small_button("×").clicked() {
                                    remove_idx = Some(idx);
                                }
                            });
                        }
                        if let Some(ri) = remove_idx {
                            state.scene_3d.face_bcs.remove(ri);
                            need_solve = true;
                        }
                    });
                    };

                    if state.ux_level == UxLevel::Beginner {
                        egui::CollapsingHeader::new(
                            RichText::new(lang.pick(
                                "⚙ 세부 유동 · 면별 경계조건 (선택)",
                                "⚙ Advanced Flow & Face BCs (Optional)",
                            ))
                            .strong(),
                        )
                        .default_open(false)
                        .show(ui, draw_cfd_and_face_bcs);
                    } else {
                        draw_cfd_and_face_bcs(ui);
                    }

                    ui.add_space(4.0);
                    draw_physical_guardrails_card(ui, state, lang);
                    } // end Sidebar3DTab::Boundary

                    if smart_ch.any() {
                        state.apply_3d_smart_change(smart_ch);
                    } else if need_solve {
                        state.push_undo_before_edit();
                        state.start_3d_solver_async();
                    }

                    // Step 3: Results & Diagnostics Card (Tabs 3 & 4: Analysis / Verify)
                    if matches!(
                        state.sidebar_3d_tab,
                        Sidebar3DTab::Analysis | Sidebar3DTab::Verify
                    ) {
                    if let Some(ref sol) = state.solution_3d.clone() {
                        if state.sidebar_3d_tab == Sidebar3DTab::Analysis {
                        ui.heading(lang.pick("3. 해석 요약 및 진단", "3. Results & Audit"));
                        if let Some((chip, why)) = state.solution_warning() {
                            ui.label(
                                RichText::new(format!("{chip} — {why}"))
                                    .size(11.5)
                                    .strong()
                                    .color(Color32::from_rgb(253, 224, 71)),
                            );
                        }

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
                                            "{} {:+.1}°C | {} {:.2}",
                                            lang.pick("마진", "Margin"),
                                            sol.spec_audit.min_temp_margin_c,
                                            lang.pick("응력 FoS", "Stress FoS"),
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
                        draw_plain_language_diagnosis_card(ui, state, sol, lang);
                        ui.add_space(4.0);
                        draw_overheat_prescriptions_card(ui, state, sol, lang);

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
                        ui.horizontal_wrapped(|ui| {
                            ui.label(
                                RichText::new(lang.pick("지표 설명:", "Glossary:"))
                                    .size(10.5)
                                    .color(Color32::from_rgb(148, 163, 184)),
                            );
                            ui.label(RichText::new("R_θ").size(10.5));
                            draw_help_button(
                                ui,
                                &mut state.active_help_topic,
                                HelpTopic::ThermalResistance,
                                lang,
                            );
                            ui.label(RichText::new("FoS").size(10.5));
                            draw_help_button(
                                ui,
                                &mut state.active_help_topic,
                                HelpTopic::SafetyFactorFos,
                                lang,
                            );
                            if sol.cfd_result.is_some() {
                                ui.label(RichText::new("ΔP").size(10.5));
                                draw_help_button(
                                    ui,
                                    &mut state.active_help_topic,
                                    HelpTopic::PressureDrop,
                                    lang,
                                );
                            }
                        });
                        ui.add_space(4.0);
                        draw_design_compare_card(ui, state, lang);

                        if let Some(ref cfd) = sol.cfd_result {
                            ui.add_space(4.0);
                            ui.columns(3, |cols| {
                                metric_box(
                                    &mut cols[0],
                                    lang.pick("압력강하 ΔP", "CFD ΔP"),
                                    &format!("{:.1} Pa", cfd.pressure_drop_pa),
                                    Color32::from_rgb(56, 189, 248),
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
                                    .color(Color32::from_rgb(125, 211, 252)),
                            );
                        }

                        if !sol.transient_frames.is_empty() {
                            ui.add_space(4.0);
                            let max_fi = sol.transient_frames.len() - 1;
                            let mut idx = state.transient_frame_idx.unwrap_or(max_fi).min(max_fi);
                            let fr = &sol.transient_frames[idx];
                            ui.horizontal_wrapped(|ui| {
                                let play_lbl = if state.transient_playing {
                                    lang.pick("⏸ 일시정지", "⏸ Pause")
                                } else {
                                    lang.pick("▶ 애니메이션 재생", "▶ Play")
                                };
                                if ui.button(play_lbl).clicked() {
                                    state.transient_playing = !state.transient_playing;
                                    if state.transient_playing && idx == max_fi {
                                        state.transient_frame_idx = Some(0);
                                        state.mesh_dirty_gpu = true;
                                    }
                                }
                                if ui.small_button("↺").clicked() {
                                    state.transient_frame_idx = Some(0);
                                    state.mesh_dirty_gpu = true;
                                }
                                for spd in [0.5_f32, 1.0, 2.0, 4.0] {
                                    ui.selectable_value(
                                        &mut state.transient_play_speed,
                                        spd,
                                        format!("{spd}×"),
                                    );
                                }
                            });
                            if ui
                                .add(Slider::new(&mut idx, 0..=max_fi).text(format!(
                                    "t = {:.1}s ({:.1}°C | Q={:.1}W)",
                                    fr.time_s,
                                    fr.t_max_k - 273.15,
                                    fr.heat_in_w
                                )))
                                .changed()
                            {
                                state.transient_playing = false;
                                state.transient_frame_idx = Some(idx);
                                state.mesh_dirty_gpu = true;
                            }
                            draw_transient_curve(ui, &sol.transient_frames, lang);
                        }

                        // v0.5.0 Virtual Thermocouple Probes & ASME V&V 20 GCI (collapsed in Beginner)
                        let is_beg_analysis = state.ux_level == UxLevel::Beginner;
                        let mut draw_probes_and_gci = |ui: &mut Ui| {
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
                                    "◎ 격자 수렴성 검증 (GCI)",
                                    "◎ Mesh Convergence (GCI)",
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
                        };

                        if is_beg_analysis {
                            ui.add_space(4.0);
                            egui::CollapsingHeader::new(lang.pick(
                                "🔬 전문가 상세 분석 (프로브 · GCI)",
                                "🔬 Expert Diagnostics (Probes · GCI)",
                            ))
                            .default_open(false)
                            .show(ui, draw_probes_and_gci);
                            ui.add_space(4.0);
                            if ui
                                .button(lang.pick(
                                    "🔬 전문가 검증(JEDEC · SPICE · NAFEMS) 보기 →",
                                    "🔬 Open Expert Verification (JEDEC · SPICE · NAFEMS) →",
                                ))
                                .clicked()
                            {
                                state.ux_level = UxLevel::Expert;
                                state.sidebar_3d_tab = Sidebar3DTab::Verify;
                            }
                        } else {
                            draw_probes_and_gci(ui);
                        }
                        } // end Analysis part 1

                        if state.sidebar_3d_tab == Sidebar3DTab::Verify {
                        // v0.6.0 IEC 60747-15 / JEDEC JESD51 Thermal Resistance & Psi_JT Report Card
                        if let Some(ref jm) = sol.jedec_metrics {
                            ui.add_space(4.0);
                            egui::CollapsingHeader::new(lang.pick(
                                "◆ IEC/JEDEC JESD51 열저항 규격 (θ_JA · θ_JC · Ψ_JT)",
                                "◆ IEC/JEDEC JESD51 Thermal Metrics (θ_JA · Ψ_JT)",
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
                                                Color32::from_rgb(248, 113, 113)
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
                                                state.status_toast = format!("{}: {}", state.lang.pick("JEDEC JESD51 CSV 저장 완료", "JEDEC JESD51 CSV saved"), path.display());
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
                            "▣ 다중 시나리오 DOE 비교 매트릭스 (파레토 분석)",
                            "▣ Multi-Scenario DOE Matrix (Pareto Trade-Off)",
                        ))
                        .default_open(state.ux_level == UxLevel::Expert)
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
                            if state.doe_is_outdated() {
                                ui.label(
                                    RichText::new(lang.pick(
                                        "⚠ 아래 표는 변경 전 조건에서 계산한 결과입니다",
                                        "⚠ The table below was computed for the previous inputs",
                                    ))
                                    .size(11.0)
                                    .color(Color32::from_rgb(253, 224, 71)),
                                );
                            }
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
                                                    Color32::from_rgb(74, 222, 128)
                                                }
                                                AuditVerdict::Marginal => {
                                                    Color32::from_rgb(250, 204, 21)
                                                }
                                                AuditVerdict::Fail => {
                                                    Color32::from_rgb(248, 113, 113)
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
                                                    state.status_toast = format!("{}: {}", state.lang.pick("DOE HTML 보고서 저장", "DOE HTML report saved"), path.display());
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
                                                    state.status_toast = format!("{}: {}", state.lang.pick("DOE CSV 저장", "DOE CSV saved"), path.display());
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
                                                    state.status_toast = format!("{}: {}", state.lang.pick("SPICE 넷리스트 저장", "SPICE netlist saved"), path.display());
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
                                    match solve_fan_operating_point(&state.scene_3d, state.fan_preset) {
                                        Ok(op) => {
                                            state.status_toast =
                                                lang.pick(&op.summary_ko, &op.summary_en).to_string();
                                            state.fan_op = Some(op);
                                        }
                                        Err(e) => state.status_toast = e.to_string(),
                                    }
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
                                        .color(Color32::from_rgb(125, 211, 252)),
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
                            "✔ NAFEMS / 해석해 V&V 솔버 검증 인증",
                            "✔ NAFEMS / Analytical V&V Benchmarks",
                        ))
                        .default_open(true)
                        .show(ui, |ui| {
                            ui.horizontal_wrapped(|ui| {
                                if ui
                                    .button(lang.pick("▶ V&V 검증 실행", "▶ Run V&V Cases"))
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
                                                    state.status_toast = format!("{}: {}", state.lang.pick("V&V 검증 인증서 저장", "V&V certificate saved"), path.display());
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
                                            Color32::from_rgb(74, 222, 128)
                                        } else {
                                            Color32::from_rgb(248, 113, 113)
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
                                                        Color32::from_rgb(248, 113, 113)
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
                            "Grid: {}×{}×{} ({} DOF) | AMG: {} iters (NR {})",
                            sol.solver_dims[0],
                            sol.solver_dims[1],
                            sol.solver_dims[2],
                            sol.solver_cells,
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
        egui::Panel::left("thermal_3d_inspector")
            .default_size(375.0)
            .resizable(true)
            .show(root_ui, |ui| {
                draw_inspector_body(ui, state);
            });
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
                        .stroke(Stroke::new(1.2, Color32::from_rgb(56, 189, 248)))
                        .inner_margin(egui::Margin::symmetric(10, 6)),
                )
                .show(root_ui, |ui| {
                    // Centered pill drag handle (tapping cycles Half <-> Expanded)
                    ui.vertical_centered(|ui| {
                        let (h_rect, h_resp) =
                            ui.allocate_exact_size(Vec2::new(46.0, 8.0), Sense::click());
                        let bar =
                            egui::Rect::from_center_size(h_rect.center(), Vec2::new(40.0, 4.0));
                        ui.painter()
                            .rect_filled(bar, 2.0, Color32::from_rgb(82, 102, 134));
                        if h_resp.clicked() {
                            state.mobile_sheet_snap =
                                if state.mobile_sheet_snap == MobileSheetSnap::Expanded {
                                    MobileSheetSnap::Half
                                } else {
                                    MobileSheetSnap::Expanded
                                };
                        }
                    });
                    // Bottom Sheet Header & Snap Controls
                    ui.horizontal(|ui| {
                        ui.label(
                            RichText::new(lang.pick("● 3D 해석 설정 패널", "● 3D Setup Sheet"))
                                .size(12.5)
                                .strong()
                                .color(Color32::from_rgb(186, 230, 253)),
                        );
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            if ui
                                .add(
                                    egui::Button::new(
                                        RichText::new(lang.pick("× 접기", "× Hide"))
                                            .size(11.2)
                                            .color(Color32::WHITE),
                                    )
                                    .fill(Color32::from_rgb(51, 65, 85))
                                    .corner_radius(7.0)
                                    .min_size(Vec2::new(0.0, 28.0)),
                                )
                                .clicked()
                            {
                                state.mobile_sheet_snap = MobileSheetSnap::Collapsed;
                            }
                            let is_exp = state.mobile_sheet_snap == MobileSheetSnap::Expanded;
                            if ui
                                .add(
                                    egui::Button::new(
                                        RichText::new(if is_exp {
                                            lang.pick("반열림", "Half")
                                        } else {
                                            lang.pick("전체", "Full")
                                        })
                                        .size(11.2),
                                    )
                                    .corner_radius(7.0)
                                    .min_size(Vec2::new(0.0, 28.0)),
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
                                .color(Color32::from_rgb(186, 230, 253)),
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
                .fill(Color32::from_rgb(20, 25, 36))
                .inner_margin(egui::Margin::symmetric(10, 5))
                .show(ui, |ui| {
                    if state.ux_level == UxLevel::Beginner && !state.show_advanced_viewport_tools {
                        ui.horizontal_wrapped(|ui| {
                            if ui
                                .selectable_value(
                                    &mut state.field_mode,
                                    FieldMode3D::Temperature,
                                    lang.pick("온도", "Temp"),
                                )
                                .changed()
                            {
                                state.mesh_dirty_gpu = true;
                            }
                            ui.checkbox(&mut state.xray_mode, "X-Ray");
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
                                    Slider::new(&mut state.slice_frac, 0.05..=0.98)
                                        .show_value(false),
                                );
                            }
                            ui.separator();
                            let mut flow_on = state.show_flux_arrows
                                || (state.scene_3d.cfd.enabled && state.show_cfd_arrows);
                            if ui
                                .checkbox(
                                    &mut flow_on,
                                    lang.pick("열·바람 흐름", "Heat/Flow"),
                                )
                                .changed()
                            {
                                state.show_flux_arrows = flow_on;
                                state.show_cfd_arrows = flow_on;
                            }
                            if ui
                                .small_button(lang.pick("맞춤(R)", "Fit(R)"))
                                .clicked()
                            {
                                let (mn, mx) = state.scene_3d.bounds();
                                state.camera.fit_bounds(mn, mx);
                                state.camera.set_preset(CameraViewPreset::Iso);
                            }
                            if ui
                                .small_button(lang.pick("+ 비교안 저장", "+ Save Snapshot"))
                                .clicked()
                            {
                                capture_design_snapshot(state);
                            }
                            if ui
                                .small_button(lang.pick("고급 보기 ▼", "Advanced ▼"))
                                .clicked()
                            {
                                state.show_advanced_viewport_tools = true;
                            }
                        });
                    } else {
                    ui.horizontal_wrapped(|ui| {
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
                                state.mesh_dirty_gpu = true;
                            }
                        }
                        ui.separator();
                        egui::ComboBox::from_id_salt("cmap_combo")
                            .width(130.0)
                            .selected_text(colormap_label(lang, state.colormap))
                            .show_ui(ui, |ui| {
                                for cm in ColormapKind::ALL {
                                    if ui
                                        .selectable_value(&mut state.colormap, cm, colormap_label(lang, cm))
                                        .changed()
                                    {
                                        state.mesh_dirty_gpu = true;
                                    }
                                }
                            });
                        ui.checkbox(&mut state.show_isotherms, lang.pick("등온", "Iso"));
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
                                .color(Color32::from_rgb(148, 163, 184)),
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
                                                state.status_toast = if state.lang == Lang::Ko { format!("열변형 GLB(최대변위 {um:.1} µm, ×{:.0})를 Kreate에 전송했습니다!", state.warpage_scale) } else { format!("Sent the warped GLB to Kreate (max. displacement {um:.1} µm, ×{:.0})", state.warpage_scale) };
                                            }
                                            Err(e) => state.status_toast = e,
                                        }
                                    } else {
                                        state.status_toast =
                                            state.lang.pick("실행 중인 Kreate를 찾을 수 없습니다.", "No running Kreate found.").into();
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
                            state.mesh_dirty_gpu = true;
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
                                state.mesh_dirty_gpu = true;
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
                                state.mesh_dirty_gpu = true;
                            }
                        }

                        draw_3d_commercial_toolbar_extras(ui, state, lang);
                    });

                    // Row 3 (Contextual): Flow Visualization Controls (Particle Advection, Density, Width, Speed)
                    let cfd_flow_on = state.scene_3d.cfd.enabled && state.show_cfd_arrows;
                    if state.show_flux_arrows || cfd_flow_on {
                        ui.add_space(2.0);
                        ui.horizontal_wrapped(|ui| {
                            ui.label(
                                RichText::new(lang.pick("흐름:", "Flow:"))
                                    .size(11.0)
                                    .color(Color32::from_rgb(148, 163, 184)),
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
                                        .range(35.0..=150.0)
                                        .speed(2.0)
                                        .suffix("%"),
                                )
                                .on_hover_text(lang.pick(
                                    "3D 유선 개수 밀도 실시간 조절 (35% ~ 150%, 재해석 불필요)",
                                    "Adjust 3D streamline density live (35% - 150%, instant GPU rebuild)",
                                ))
                                .changed()
                            {
                                state.flow_style.density = (dens_pct / 100.0).clamp(0.35, 1.50);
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
                                RichText::new(lang.pick("속도", "Speed"))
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
                                "입자 비행 및 발광 펄스 이동 속도 배율 (0.25× ~ 2.50×)",
                                "Particle advection & luminous pulse speed multiplier",
                            ));

                            if !state.flow_style.is_default()
                                && ui
                                    .small_button(lang.pick("초기화", "Reset"))
                                    .clicked()
                            {
                                state.flow_style = FlowVizSettings::default();
                                state.flow_dirty_gpu = true;
                            }

                            ui.separator();
                            if state.show_flux_arrows {
                                ui.label(
                                    RichText::new(lang.pick(
                                        "● 열유속: 백금→산호",
                                        "● Heat: Gold→Coral",
                                    ))
                                    .size(10.8)
                                    .color(Color32::from_rgb(252, 204, 112)),
                                );
                            }
                            if cfd_flow_on {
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
                    ui.horizontal_wrapped(|ui| {
                        if ui
                            .small_button(lang.pick("+ 비교안 저장", "+ Save Snapshot"))
                            .clicked()
                        {
                            capture_design_snapshot(state);
                        }
                        if state.ux_level == UxLevel::Beginner
                            && ui
                                .small_button(lang.pick("간편 보기 ▲", "Simple ▲"))
                                .clicked()
                        {
                            state.show_advanced_viewport_tools = false;
                        }
                    });
                    }
                });
            } // end if !is_mobile desktop toolbar

            draw_picked_face_bc_bar(ui, state, lang);

            // Compact Viewport Transient Timeline & CFD Telemetry Strip
            if let Some(ref sol) = state.solution_3d.clone() {
                let has_trans = sol.transient_frames.len() >= 2;
                let has_cfd = sol.cfd_result.is_some();
                if has_trans || has_cfd {
                    egui::Frame::NONE
                        .fill(Color32::from_rgb(15, 20, 30))
                        .inner_margin(egui::Margin::symmetric(10, 4))
                        .show(ui, |ui| {
                            ui.horizontal_wrapped(|ui| {
                                if has_trans {
                                    let max_fi = sol.transient_frames.len() - 1;
                                    let mut idx =
                                        state.transient_frame_idx.unwrap_or(max_fi).min(max_fi);
                                    let fr = &sol.transient_frames[idx];
                                    let play_btn = if state.transient_playing {
                                        lang.pick("⏸ 일시정지", "⏸ Pause")
                                    } else {
                                        lang.pick("▶ 재생", "▶ Play")
                                    };
                                    if ui.button(play_btn).clicked() {
                                        state.transient_playing = !state.transient_playing;
                                        if state.transient_playing && idx == max_fi {
                                            state.transient_frame_idx = Some(0);
                                            state.mesh_dirty_gpu = true;
                                        }
                                    }
                                    if ui.small_button("⏮").clicked() {
                                        state.transient_frame_idx = Some(0);
                                        state.mesh_dirty_gpu = true;
                                    }
                                    if ui
                                        .add(Slider::new(&mut idx, 0..=max_fi).text(format!(
                                            "t = {:.1}s / {:.0}s  (Tmax {:.1}°C)",
                                            fr.time_s,
                                            state.scene_3d.transient_duration_s,
                                            fr.t_max_k - 273.15
                                        )))
                                        .changed()
                                    {
                                        state.transient_playing = false;
                                        state.transient_frame_idx = Some(idx);
                                        state.mesh_dirty_gpu = true;
                                    }
                                    for spd in [0.5_f32, 1.0, 2.0, 4.0] {
                                        ui.selectable_value(
                                            &mut state.transient_play_speed,
                                            spd,
                                            format!("{spd}×"),
                                        );
                                    }
                                }
                                if has_trans && has_cfd {
                                    ui.separator();
                                }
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
                                        .size(12.0)
                                        .color(Color32::from_rgb(125, 211, 252)),
                                    );
                                }
                            });
                        });
                }
            }

            if state.assistant_open {
                egui::Panel::bottom("kthermo_assistant_panel")
                    .frame(egui::Frame::NONE.inner_margin(egui::Margin::symmetric(8, 4)))
                    .show(ui, |ui| {
                        draw_assistant_bar(ui, state, lang);
                    });
            }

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

            // v0.8.0 / v1.2.0 Clip-Plane & Visibility Aware 3D Surface & Part Direct-Manipulation Picking
            let aspect = rect.width().max(1.0) / rect.height().max(1.0);
            let do_pick =
                resp.clicked() || (probe_drag_mode && resp.dragged_by(egui::PointerButton::Primary));
            if do_pick {
                if let Some(pos) = resp.interact_pointer_pos() {
                    let nx = ((pos.x - rect.left()) / rect.width().max(1.0)).clamp(0.0, 1.0);
                    let ny = ((pos.y - rect.top()) / rect.height().max(1.0)).clamp(0.0, 1.0);
                    if resp.clicked() {
                        let hit_face = pick_body_face_ex(
                            &state.camera,
                            aspect,
                            nx,
                            ny,
                            &state.scene_3d,
                            &state.hidden_bodies,
                            state.slice_axis,
                            state.slice_frac,
                        );
                        if state.cae.face_pick_mode {
                            state.cae.picked_face = hit_face;
                            if let Some(ref pf) = state.cae.picked_face {
                                state.status_toast = if state.lang == Lang::Ko { format!("면 선택 완료: {} ({:?})", pf.body_name, pf.face_side) } else { format!("Face selected: {} ({:?})", pf.body_name, pf.face_side) };
                            }
                        } else {
                            state.selected_body_3d = hit_face;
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
                    if mesh_tris <= 25_000 {
                        let nx = ((pos.x - rect.left()) / rect.width().max(1.0)).clamp(0.0, 1.0);
                        let ny = ((pos.y - rect.top()) / rect.height().max(1.0)).clamp(0.0, 1.0);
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
                }
            } else {
                state.hover_point = None;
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
                FieldMode3D::DeltaT => "ΔT°C",
            };
            // The difference view always uses the diverging map.
            let bar_map = if state.field_mode == FieldMode3D::DeltaT {
                ColormapKind::Coolwarm
            } else {
                state.colormap
            };
            // On phones the buttons at the bottom right must not cover the minimum of the scale.
            let mut bar_rect = rect;
            if is_mobile {
                let free = rect.height() - MOBILE_FAB_H - 78.0;
                bar_rect.set_height(rect.height().min(free / 0.48));
            }
            draw_colorbar_overlay(
                ui.painter(),
                bar_rect,
                bar_map,
                scalar_range.0,
                scalar_range.1,
                unit,
            );
            draw_interactive_colorbar_hud(&ctx, bar_rect, scalar_range, state);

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
            } else {
                draw_desktop_viewport_direct_gizmos(&ctx, rect, state);
            }

            // In-Canvas 3D Part Direct-Manipulation Popover (Material, Power, Visibility, 1-Tap Face BC)
            draw_selected_3d_part_popover(&ctx, rect, aspect, state, is_mobile);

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
                            .stroke(Stroke::new(1.0, Color32::from_rgb(56, 189, 248)))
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
                                            .color(Color32::from_rgb(186, 230, 253)),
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

/// Interactive colorbar lock button + direct upper/lower drag-to-scale overlay over the 3D colorbar legend.
fn draw_interactive_colorbar_hud(
    ctx: &egui::Context,
    viewport_rect: egui::Rect,
    scalar_range: (f32, f32),
    state: &mut AppState,
) {
    let lang = state.lang;
    let bar_h = (viewport_rect.height() * 0.48).clamp(110.0, 240.0);
    let right = viewport_rect.right() - 18.0;
    let top = viewport_rect.top() + 48.0;

    // 1. Compact [🔓 자동 / 🔒 고정] lock pill tucked cleanly above the colorbar
    egui::Area::new(egui::Id::new("colorbar_lock_pill"))
        .fixed_pos(egui::pos2(right - 74.0, (top - 36.0).max(viewport_rect.top() + 8.0)))
        .order(egui::Order::Foreground)
        .fade_in(false)
        .show(ctx, |ui| {
            let locked = state.lock_color_range;
            let lbl = if locked {
                lang.pick("● 범위고정", "● Locked")
            } else {
                lang.pick("● 자동척도", "● Auto")
            };
            if ui
                .add(
                    egui::Button::new(RichText::new(lbl).size(10.0).color(if locked {
                        Color32::from_rgb(253, 224, 71)
                    } else {
                        Color32::from_rgb(180, 196, 218)
                    }))
                    .fill(Color32::from_rgba_unmultiplied(15, 22, 34, 218))
                    .stroke(Stroke::new(
                        0.8,
                        if locked {
                            Color32::from_rgb(245, 158, 11)
                        } else {
                            Color32::from_rgb(52, 68, 96)
                        },
                    ))
                    .corner_radius(6.0)
                    .min_size(Vec2::new(72.0, 20.0)),
                )
                .on_hover_text(lang.pick(
                    "컬러바 상/하단을 드래그해 온도 범위를 직접 조절할 수 있습니다 (더블클릭: 자동 척도 복원)",
                    "Drag top/bottom half of colorbar to adjust max/min scale directly (Double-click: reset auto)",
                ))
                .clicked()
            {
                state.lock_color_range = !state.lock_color_range;
                if state.lock_color_range {
                    state.manual_color_min = scalar_range.0;
                    state.manual_color_max = scalar_range.1;
                }
                state.mesh_dirty_gpu = true;
            }
        });

    // 2. Invisible direct-drag hit-zone over the colorbar (upper half adjusts max, lower half adjusts min)
    egui::Area::new(egui::Id::new("colorbar_drag_zone"))
        .fixed_pos(egui::pos2(right - 76.0, top - 10.0))
        .order(egui::Order::Middle)
        .fade_in(false)
        .show(ctx, |ui| {
            let (_, d_resp) =
                ui.allocate_exact_size(Vec2::new(80.0, bar_h + 20.0), Sense::click_and_drag());
            if d_resp.double_clicked() {
                state.lock_color_range = false;
                state.mesh_dirty_gpu = true;
            } else if d_resp.dragged() {
                let dy = d_resp.drag_delta().y;
                if dy.abs() > 0.2 {
                    if !state.lock_color_range {
                        state.lock_color_range = true;
                        state.manual_color_min = scalar_range.0;
                        state.manual_color_max = scalar_range.1;
                    }
                    let span = (state.manual_color_max - state.manual_color_min)
                        .abs()
                        .max(2.0);
                    let delta_v = -dy * (span / bar_h.max(60.0)) * 0.85;
                    let is_upper = d_resp
                        .interact_pointer_pos()
                        .is_none_or(|p| p.y < top + bar_h * 0.5);
                    if is_upper {
                        state.manual_color_max =
                            (state.manual_color_max + delta_v).max(state.manual_color_min + 0.5);
                    } else {
                        state.manual_color_min =
                            (state.manual_color_min + delta_v).min(state.manual_color_max - 0.5);
                    }
                    state.mesh_dirty_gpu = true;
                }
            }
        });
}

/// Floating Desktop Direct-Manipulation Slice Scrubber & CFD Wind Direction/Velocity Gizmo Pill.
fn draw_desktop_viewport_direct_gizmos(
    ctx: &egui::Context,
    rect: egui::Rect,
    state: &mut AppState,
) {
    let has_slice = state.slice_axis != SliceAxis::None;
    let has_cfd = state.scene_3d.cfd.enabled;
    if !has_slice && !has_cfd {
        return;
    }
    let lang = state.lang;
    let pos = egui::pos2(
        (rect.right() - 320.0).max(rect.left() + 220.0),
        (rect.bottom() - 44.0).max(rect.top() + 40.0),
    );
    egui::Area::new(egui::Id::new("desktop_vp_direct_gizmos"))
        .fixed_pos(pos)
        .order(egui::Order::Foreground)
        .fade_in(false)
        .show(ctx, |ui| {
            egui::Frame::NONE
                .fill(Color32::from_rgba_unmultiplied(15, 22, 34, 228))
                .stroke(Stroke::new(1.0, Color32::from_rgb(56, 118, 176)))
                .corner_radius(14.0)
                .inner_margin(egui::Margin::symmetric(10, 4))
                .show(ui, |ui| {
                    ui.horizontal(|ui| {
                        ui.spacing_mut().item_spacing.x = 5.0;
                        if has_cfd {
                            let ax_lbl = match state.scene_3d.cfd.axis {
                                CfdFlowAxis::PosX => "+X",
                                CfdFlowAxis::NegX => "-X",
                                CfdFlowAxis::PosY => "+Y",
                                CfdFlowAxis::NegY => "-Y",
                            };
                            if ui
                                .small_button(format!("🌀 {ax_lbl} ↻"))
                                .on_hover_text(lang.pick(
                                    "클릭하여 냉각 바람 방향(+X/+Y/-X/-Y) 즉시 회전",
                                    "Click to rotate CFD airflow direction (+X/+Y/-X/-Y)",
                                ))
                                .clicked()
                            {
                                state.push_undo_snapshot();
                                state.scene_3d.cfd.axis = match state.scene_3d.cfd.axis {
                                    CfdFlowAxis::PosX => CfdFlowAxis::PosY,
                                    CfdFlowAxis::PosY => CfdFlowAxis::NegX,
                                    CfdFlowAxis::NegX => CfdFlowAxis::NegY,
                                    CfdFlowAxis::NegY => CfdFlowAxis::PosX,
                                };
                                state.commit_scene();
                                state.start_3d_solver_async();
                            }
                            if ui.small_button("−").clicked() {
                                state.push_undo_snapshot();
                                state.scene_3d.cfd.inlet_velocity_m_s =
                                    (state.scene_3d.cfd.inlet_velocity_m_s - 0.5).clamp(0.2, 15.0);
                                state.commit_scene();
                                state.start_3d_solver_async();
                            }
                            ui.label(
                                RichText::new(format!(
                                    "{:.1}m/s",
                                    state.scene_3d.cfd.inlet_velocity_m_s
                                ))
                                .size(11.0)
                                .monospace()
                                .color(Color32::from_rgb(125, 211, 252)),
                            );
                            if ui.small_button("+").clicked() {
                                state.push_undo_snapshot();
                                state.scene_3d.cfd.inlet_velocity_m_s =
                                    (state.scene_3d.cfd.inlet_velocity_m_s + 0.5).clamp(0.2, 15.0);
                                state.commit_scene();
                                state.start_3d_solver_async();
                            }
                        }
                        if has_cfd && has_slice {
                            ui.separator();
                        }
                        if has_slice {
                            let s_lbl = match state.slice_axis {
                                SliceAxis::X => "✂X",
                                SliceAxis::Y => "✂Y",
                                SliceAxis::Z => "✂Z",
                                SliceAxis::None => "✂",
                            };
                            if ui.small_button(format!("{s_lbl}↻")).clicked() {
                                state.slice_axis = match state.slice_axis {
                                    SliceAxis::X => SliceAxis::Y,
                                    SliceAxis::Y => SliceAxis::Z,
                                    SliceAxis::Z => SliceAxis::None,
                                    SliceAxis::None => SliceAxis::X,
                                };
                            }
                            ui.add(
                                Slider::new(&mut state.slice_frac, 0.05..=0.98).show_value(false),
                            );
                        }
                    });
                });
        });
}

/// Floating In-Place 3D Component Direct-Manipulation Popover:
/// Clicking any 3D part in the viewport lets the user immediately inspect & edit its Material,
/// Power Load `Q [W]` (with a live heatmap preview), Visibility, and Face Boundary Conditions.
fn draw_selected_3d_part_popover(
    ctx: &egui::Context,
    rect: egui::Rect,
    aspect: f32,
    state: &mut AppState,
    is_mobile: bool,
) {
    if state.cae.face_pick_mode {
        return;
    }
    let Some(sel) = state.selected_body_3d.clone() else {
        return;
    };
    if sel.body_idx >= state.scene_3d.bodies.len() {
        state.selected_body_3d = None;
        return;
    }
    let lang = state.lang;

    let card_w = if is_mobile { 228.0 } else { 248.0 };
    let default_pos = egui::pos2(
        rect.left() + 14.0,
        rect.top() + if is_mobile { 98.0 } else { 14.0 },
    );
    let anchor = state
        .camera
        .project_to_screen(aspect, sel.pos_m)
        .map(|(nx, ny)| {
            let sx = rect.left() + nx * rect.width() + 18.0;
            let sy = rect.top() + ny * rect.height() - 32.0;
            let max_x = (rect.right() - card_w - 92.0).max(rect.left() + 8.0);
            let min_y = rect.top() + if is_mobile { 94.0 } else { 12.0 };
            let max_y = (rect.bottom() - 185.0).max(min_y);
            egui::pos2(sx.clamp(rect.left() + 8.0, max_x), sy.clamp(min_y, max_y))
        })
        .unwrap_or(default_pos);

    let body_peak_c = state.solution_3d.as_ref().and_then(|sol| {
        sol.body_summaries
            .iter()
            .find(|s| s.name == sel.body_name)
            .map(|s| s.t_max_k - 273.15)
    });

    let mut close_pop = false;
    let mut hide_clicked = false;
    let mut mat_changed = false;
    let mut face_bc_action: Option<Option<FaceBoundaryKind>> = None;
    let mut pop_smart = SmartChange::default();

    egui::Area::new(egui::Id::new("part_3d_direct_popover"))
        .fixed_pos(anchor)
        .order(egui::Order::Foreground)
        .fade_in(false)
        .show(ctx, |ui| {
            ui.set_max_width(card_w);
            egui::Frame::NONE
                .fill(Color32::from_rgba_unmultiplied(14, 21, 34, 240))
                .stroke(Stroke::new(1.2, Color32::from_rgb(56, 189, 248)))
                .corner_radius(9.0)
                .inner_margin(egui::Margin::symmetric(9, 7))
                .show(ui, |ui| {
                    let body = &mut state.scene_3d.bodies[sel.body_idx];
                    ui.horizontal(|ui| {
                        ui.label(
                            RichText::new(format!("▣ {}", body.name))
                                .size(11.8)
                                .strong()
                                .color(Color32::from_rgb(186, 230, 253)),
                        );
                        if let Some(tc) = body_peak_c {
                            ui.label(
                                RichText::new(format!("{tc:.1}°C"))
                                    .size(11.2)
                                    .strong()
                                    .monospace()
                                    .color(Color32::from_rgb(253, 186, 116)),
                            );
                        }
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            if ui.small_button("×").clicked() {
                                close_pop = true;
                            }
                            if ui
                                .small_button(lang.pick("숨김", "Hide"))
                                .on_hover_text(lang.pick(
                                    "이 부품을 숨겨 내부 발열 부품을 직접 확인·클릭합니다",
                                    "Hide this body to inspect or click internal components",
                                ))
                                .clicked()
                            {
                                hide_clicked = true;
                            }
                        });
                    });

                    // 1-Tap Material Selector
                    ui.horizontal(|ui| {
                        ui.label(
                            RichText::new(lang.pick("재질:", "Mat:"))
                                .size(10.8)
                                .color(Color32::from_rgb(165, 182, 206)),
                        );
                        if draw_categorized_material_combo(
                            ui,
                            "pop_3d_mat_cb",
                            card_w - 58.0,
                            &mut body.material,
                            false,
                            lang,
                        ) {
                            body.custom_material = None;
                            mat_changed = true;
                        }
                    });

                    // Direct Power Q [W] or Fixed Temperature Control (live preview while dragging)
                    if let Some(ref mut tf) = body.fixed_temperature_k {
                        let mut tc = *tf - 273.15;
                        let ch = SmartParam::new(
                            "pop_3d_fix_t",
                            lang.pick("고정 온도", "Fixed Temp"),
                            &mut tc,
                            -40.0..=600.0,
                            1.0,
                            25.0,
                        )
                        .unit(" °C", UnitDomain::TempC)
                        .show(ui, lang);
                        if ch.any() {
                            *tf = tc + 273.15;
                            pop_smart.merge(ch);
                        }
                    } else {
                        let ch = SmartParam::new(
                            "pop_3d_q_w",
                            lang.pick("부품 발열량", "Heat Load"),
                            &mut body.heat_power_w,
                            0.0..=300.0,
                            1.0,
                            65.0,
                        )
                        .unit(" W", UnitDomain::PowerW)
                        .safe_zone(95.0, 180.0)
                        .presets(&[
                            PresetChip::new("0W", 0.0),
                            PresetChip::new("25W", 25.0),
                            PresetChip::new("65W", 65.0),
                            PresetChip::new("125W", 125.0),
                        ])
                        .show(ui, lang);
                        pop_smart.merge(ch);
                    }

                    // Quick 1-Tap Face Boundary Condition on the clicked face
                    ui.add_space(2.0);
                    ui.horizontal_wrapped(|ui| {
                        ui.spacing_mut().item_spacing = Vec2::new(3.0, 3.0);
                        ui.label(
                            RichText::new(format!(
                                "{}:",
                                lang.pick(sel.face_side.label_ko(), sel.face_side.label_en())
                            ))
                            .size(10.2)
                            .color(Color32::from_rgb(148, 163, 184)),
                        );
                        if ui.small_button(lang.pick("🌀팬냉각", "🌀Fan")).clicked() {
                            face_bc_action = Some(Some(FaceBoundaryKind::Convection {
                                h_w_m2_k: 85.0,
                                t_amb_k: state.scene_3d.t_ambient_k,
                            }));
                        }
                        if ui.small_button(lang.pick("❄25°C", "❄25°C")).clicked() {
                            face_bc_action =
                                Some(Some(FaceBoundaryKind::FixedTemp { t_k: 298.15 }));
                        }
                        if ui.small_button(lang.pick("▪단열", "▪Adiab")).clicked() {
                            face_bc_action = Some(Some(FaceBoundaryKind::Adiabatic));
                        }
                        let has_face_bc = state.scene_3d.face_bcs.iter().any(|bc| {
                            bc.side == sel.face_side
                                && bc.body_name.as_deref() == Some(sel.body_name.as_str())
                        });
                        if has_face_bc && ui.small_button(lang.pick("해제", "Clear")).clicked() {
                            face_bc_action = Some(None);
                        }
                    });
                });
        });

    if hide_clicked {
        state.sync_hidden_bodies_len();
        if let Some(slot) = state.hidden_bodies.get_mut(sel.body_idx) {
            *slot = true;
            state.mesh_dirty_gpu = true;
        }
        state.selected_body_3d = None;
    } else if close_pop {
        state.selected_body_3d = None;
    }

    if let Some(bc_opt) = face_bc_action {
        state.push_undo_snapshot();
        state.scene_3d.face_bcs.retain(|bc| {
            !(bc.side == sel.face_side && bc.body_name.as_deref() == Some(sel.body_name.as_str()))
        });
        if let Some(kind) = bc_opt {
            state.scene_3d.face_bcs.push(FaceBoundaryPatch {
                body_name: Some(sel.body_name),
                side: sel.face_side,
                kind,
            });
        }
        state.commit_scene();
        state.start_3d_solver_async();
    } else if mat_changed {
        state.push_undo_before_edit();
        if state.is_parametric_heatsink() && sel.body_idx == 2 {
            state.heatsink_params.material = state.scene_3d.bodies[sel.body_idx].material;
        }
        state.commit_scene();
        state.start_3d_solver_async();
    } else if pop_smart.any() {
        if state.is_parametric_heatsink() && state.scene_3d.bodies[sel.body_idx].heat_power_w > 0.0
        {
            state.heatsink_params.heat_load_w = state.scene_3d.bodies[sel.body_idx].heat_power_w;
        }
        state.apply_3d_smart_change(pop_smart);
    }
}

/// Summary of a solve for the status line. The English text of the solver does not mention parts
/// above their temperature limit, the Korean one does.
fn diagnosis(lang: Lang, sol: &ThermalSolution3D) -> String {
    let hot = sol
        .body_summaries
        .iter()
        .find(|b| b.t_max_k > b.max_service_t_k);
    match (lang, hot) {
        (Lang::Ko, _) => sol.diagnosis_ko.clone(),
        (Lang::En, None) => sol.diagnosis_en.clone(),
        (Lang::En, Some(b)) => format!(
            "Warning: '{}' exceeds its limit of {:.1}°C | {}",
            b.name,
            b.max_service_t_k - 273.15,
            sol.diagnosis_en
        ),
    }
}

fn ready_text(lang: Lang) -> &'static str {
    lang.pick(
        "준비 완료 — 프리셋을 선택하거나 Kreate와 실시간 연동하세요.",
        "Ready — choose a preset or connect to Kreate.",
    )
}

/// Height of the floating button column on phones.
const MOBILE_FAB_H: f32 = 144.0;

fn draw_mobile_viewport_hud(ctx: &egui::Context, rect: egui::Rect, state: &mut AppState) {
    let lang = state.lang;

    // 1. Top-Left Floating Live Thermal Verdict + Live ΔT Badge or Async Progress Pill
    let verdict = egui::Area::new(egui::Id::new("mobile_vp_verdict"))
        .fixed_pos(egui::pos2(rect.left() + 8.0, rect.top() + 8.0))
        .order(egui::Order::Foreground)
        .fade_in(false)
        .show(ctx, |ui| {
            if let Some(ref job) = state.active_job {
                let pct = job.progress_pct.load(Ordering::Relaxed);
                let mut cancel = false;
                egui::Frame::NONE
                    .fill(Color32::from_rgba_unmultiplied(15, 28, 48, 232))
                    .stroke(Stroke::new(1.0, Color32::from_rgb(56, 189, 248)))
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
                                .color(Color32::from_rgb(125, 211, 252)),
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
                        Color32::from_rgb(74, 222, 128),
                        Color32::from_rgba_unmultiplied(12, 34, 24, 224),
                    ),
                    AuditVerdict::Marginal => (
                        "▲ MARGINAL",
                        Color32::from_rgb(251, 191, 36),
                        Color32::from_rgba_unmultiplied(44, 30, 12, 224),
                    ),
                    AuditVerdict::Fail => (
                        "▲ FAIL",
                        Color32::from_rgb(248, 113, 113),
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
                            ui.spacing_mut().item_spacing.x = 5.0;
                            if state.solution_warning().is_none() {
                                ui.label(RichText::new(v_lbl).size(11.5).strong().color(v_col));
                            }
                            ui.label(
                                RichText::new(format!("{:.1}°C", sol.t_max_k - 273.15))
                                    .size(12.0)
                                    .strong()
                                    .color(Color32::WHITE),
                            );
                            draw_delta_badge_inline(ui, state);
                        });
                    });
            }
        });

    // 2. Top-Left Floating Quick View & Field Pill Strip (leaves space for colorbar on far right)
    egui::Area::new(egui::Id::new("mobile_vp_quickbar"))
        .fixed_pos(egui::pos2(
            rect.left() + 8.0,
            // The chip above grows when it carries the ΔT badge.
            (rect.top() + 44.0).max(verdict.response.rect.bottom() + 4.0),
        ))
        .order(egui::Order::Foreground)
        .fade_in(false)
        .show(ctx, |ui| {
            ui.set_max_width((rect.width() - 80.0).max(180.0));
            egui::Frame::NONE
                .fill(Color32::from_rgba_unmultiplied(15, 21, 34, 224))
                .stroke(Stroke::new(1.0, Color32::from_rgb(48, 64, 92)))
                .corner_radius(10.0)
                .inner_margin(egui::Margin::symmetric(6, 5))
                .show(ui, |ui| {
                    ui.spacing_mut().item_spacing = egui::vec2(4.0, 4.0);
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
                                        .size(11.2)
                                        .strong()
                                        .color(Color32::from_rgb(186, 230, 253)),
                                )
                                .fill(Color32::from_rgb(28, 56, 90))
                                .corner_radius(7.0)
                                .min_size(Vec2::new(0.0, 28.0)),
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
                        if ui
                            .add(
                                egui::Button::new(
                                    RichText::new(lang.pick("맞춤", "Fit")).size(11.0),
                                )
                                .fill(Color32::from_rgb(28, 36, 52))
                                .corner_radius(7.0)
                                .min_size(Vec2::new(0.0, 28.0)),
                            )
                            .clicked()
                        {
                            let (mn, mx) = state.scene_3d.bounds();
                            state.camera.fit_bounds(mn, mx);
                            state.camera.set_preset(CameraViewPreset::Iso);
                        }
                        if ui
                            .add(
                                egui::Button::new(RichText::new("Top").size(11.0))
                                    .fill(Color32::from_rgb(28, 36, 52))
                                    .corner_radius(7.0)
                                    .min_size(Vec2::new(0.0, 28.0)),
                            )
                            .clicked()
                        {
                            state.camera.set_preset(CameraViewPreset::Top);
                        }

                        // X-Ray Toggle
                        let xr = state.xray_mode;
                        if ui
                            .add(
                                egui::Button::new(RichText::new("X-Ray").size(11.0).color(if xr {
                                    Color32::WHITE
                                } else {
                                    Color32::from_rgb(168, 182, 204)
                                }))
                                .fill(if xr {
                                    Color32::from_rgb(38, 102, 168)
                                } else {
                                    Color32::from_rgb(28, 36, 52)
                                })
                                .corner_radius(7.0)
                                .min_size(Vec2::new(0.0, 28.0)),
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
                                    RichText::new(lang.pick("열흐름", "Flow")).size(11.0).color(
                                        if fl {
                                            Color32::WHITE
                                        } else {
                                            Color32::from_rgb(168, 182, 204)
                                        },
                                    ),
                                )
                                .fill(if fl {
                                    Color32::from_rgb(202, 102, 22)
                                } else {
                                    Color32::from_rgb(28, 36, 52)
                                })
                                .corner_radius(7.0)
                                .min_size(Vec2::new(0.0, 28.0)),
                            )
                            .clicked()
                        {
                            state.show_flux_arrows = !state.show_flux_arrows;
                        }

                        // Slice Axis Cycle (Off -> X -> Y -> Z)
                        let sl_lbl = match state.slice_axis {
                            SliceAxis::None => lang.pick("단면", "Slice"),
                            SliceAxis::X => lang.pick("단면 X", "Slice X"),
                            SliceAxis::Y => lang.pick("단면 Y", "Slice Y"),
                            SliceAxis::Z => lang.pick("단면 Z", "Slice Z"),
                        };
                        let sl_on = state.slice_axis != SliceAxis::None;
                        if ui
                            .add(
                                egui::Button::new(RichText::new(sl_lbl).size(11.0).color(
                                    if sl_on {
                                        Color32::WHITE
                                    } else {
                                        Color32::from_rgb(168, 182, 204)
                                    },
                                ))
                                .fill(if sl_on {
                                    Color32::from_rgb(14, 116, 144)
                                } else {
                                    Color32::from_rgb(28, 36, 52)
                                })
                                .corner_radius(7.0)
                                .min_size(Vec2::new(0.0, 28.0)),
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

                        // CFD Wind Direction 1-Tap Rotation Gizmo (when CFD is enabled)
                        if state.scene_3d.cfd.enabled {
                            let ax_txt = match state.scene_3d.cfd.axis {
                                CfdFlowAxis::PosX => "🌀+X↻",
                                CfdFlowAxis::NegX => "🌀-X↻",
                                CfdFlowAxis::PosY => "🌀+Y↻",
                                CfdFlowAxis::NegY => "🌀-Y↻",
                            };
                            if ui
                                .add(
                                    egui::Button::new(
                                        RichText::new(ax_txt)
                                            .size(10.8)
                                            .color(Color32::from_rgb(125, 211, 252)),
                                    )
                                    .fill(Color32::from_rgb(20, 46, 70))
                                    .corner_radius(7.0)
                                    .min_size(Vec2::new(0.0, 28.0)),
                                )
                                .clicked()
                            {
                                state.push_undo_snapshot();
                                state.scene_3d.cfd.axis = match state.scene_3d.cfd.axis {
                                    CfdFlowAxis::PosX => CfdFlowAxis::PosY,
                                    CfdFlowAxis::PosY => CfdFlowAxis::NegX,
                                    CfdFlowAxis::NegX => CfdFlowAxis::NegY,
                                    CfdFlowAxis::NegY => CfdFlowAxis::PosX,
                                };
                                state.commit_scene();
                                state.start_3d_solver_async();
                            }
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
                        ui.horizontal_wrapped(|ui| {
                            ui.spacing_mut().item_spacing.x = 4.0;
                            let pts = state.flow_style.show_particles;
                            if ui
                                .add(
                                    egui::Button::new(
                                        RichText::new(lang.pick("입자", "Pts")).size(10.8).color(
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
                                    .corner_radius(6.0)
                                    .min_size(Vec2::new(0.0, 26.0)),
                                )
                                .clicked()
                            {
                                state.flow_style.show_particles = !state.flow_style.show_particles;
                            }

                            ui.label(
                                RichText::new(lang.pick("밀도", "Den"))
                                    .size(10.4)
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
                                    .size(10.4)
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
                                        RichText::new(spd_lbl)
                                            .size(10.8)
                                            .color(Color32::from_rgb(186, 230, 253)),
                                    )
                                    .fill(Color32::from_rgb(28, 36, 52))
                                    .corner_radius(6.0)
                                    .min_size(Vec2::new(0.0, 26.0)),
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
    let fab_x = (rect.right() - 96.0).max(rect.left() + 10.0);
    let fab_y = (rect.bottom() - MOBILE_FAB_H).max(rect.top() + 86.0);
    egui::Area::new(egui::Id::new("mobile_vp_fabs"))
        .fixed_pos(egui::pos2(fab_x, fab_y))
        .order(egui::Order::Foreground)
        .fade_in(false)
        .show(ctx, |ui| {
            ui.vertical(|ui| {
                ui.spacing_mut().item_spacing.y = 7.0;

                // FAB 1: Run 3D Solve
                let solving = state.active_job.is_some();
                if ui
                    .add_enabled(
                        !solving,
                        egui::Button::new(
                            RichText::new(lang.pick("▶ 해석", "▶ Solve"))
                                .size(13.0)
                                .strong()
                                .color(Color32::WHITE),
                        )
                        .fill(Color32::from_rgb(230, 108, 34))
                        .stroke(Stroke::new(1.0, Color32::from_rgb(253, 186, 116)))
                        .corner_radius(20.0)
                        .min_size(Vec2::new(86.0, 40.0)),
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
                            .size(12.0)
                            .strong()
                            .color(Color32::WHITE),
                        )
                        .fill(if is_probe {
                            Color32::from_rgb(16, 128, 92)
                        } else {
                            Color32::from_rgb(26, 36, 54)
                        })
                        .stroke(Stroke::new(
                            1.0,
                            if is_probe {
                                Color32::from_rgb(52, 211, 153)
                            } else {
                                Color32::from_rgb(71, 85, 105)
                            },
                        ))
                        .corner_radius(20.0)
                        .min_size(Vec2::new(86.0, 38.0)),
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
                            .size(12.5)
                            .strong()
                            .color(Color32::WHITE),
                        )
                        .fill(if sheet_open {
                            Color32::from_rgb(51, 65, 85)
                        } else {
                            Color32::from_rgb(38, 102, 168)
                        })
                        .stroke(Stroke::new(1.0, Color32::from_rgb(96, 185, 255)))
                        .corner_radius(20.0)
                        .min_size(Vec2::new(86.0, 40.0)),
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
        let pts: Vec<egui::Pos2> = state.active_touches.values().copied().take(2).collect();
        let dist = pts[0].distance(pts[1]).max(5.0);
        let center = egui::pos2(0.5 * (pts[0].x + pts[1].x), 0.5 * (pts[0].y + pts[1].y));
        if let (Some(prev_d), Some(prev_c)) = (state.prev_pinch_dist, state.prev_pinch_center) {
            let ratio = prev_d / dist;
            state.camera.zoom(ratio);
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
        let scroll = ctx.input(|i| i.smooth_scroll_delta.y);
        if scroll.abs() > 0.1 {
            let factor = (-scroll * 0.0022).exp();
            state.camera.zoom(factor);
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

                *changed |= SmartParam::new(
                    "cyc_mdot",
                    lang.pick("작동유체 질량유량", "Working Fluid Mass Flow"),
                    &mut state.cycle_cfg.mass_flow_kg_s,
                    0.01..=200.0,
                    0.5,
                    12.0,
                )
                .logarithmic(true)
                .unit(" kg/s", UnitDomain::Dimensionless)
                .presets(&[
                    PresetChip::new("0.1 kg/s", 0.1),
                    PresetChip::new("2.0 kg/s", 2.0),
                    PresetChip::new("25 kg/s", 25.0),
                    PresetChip::new("100 kg/s", 100.0),
                ])
                .show(ui, lang)
                .any();

                match state.cycle_cfg.kind {
                    CycleKind::Otto | CycleKind::Diesel | CycleKind::Stirling => {
                        *changed |= SmartParam::new(
                            "cyc_rv",
                            lang.pick("체적 압축비 r_v", "Compression Ratio r_v"),
                            &mut state.cycle_cfg.compression_ratio,
                            2.0..=24.0,
                            0.5,
                            10.0,
                        )
                        .safe_zone(13.5, 19.0)
                        .presets(&[
                            PresetChip::new(lang.pick("8.5 가솔린", "8.5 SI"), 8.5),
                            PresetChip::new(lang.pick("11.5 고압축", "11.5 High"), 11.5),
                            PresetChip::new(lang.pick("18.0 디젤", "18.0 CI"), 18.0),
                        ])
                        .show(ui, lang)
                        .any();
                        if state.cycle_cfg.kind == CycleKind::Diesel {
                            *changed |= SmartParam::new(
                                "cyc_rc",
                                lang.pick("단절비 r_c", "Cutoff Ratio r_c"),
                                &mut state.cycle_cfg.cutoff_ratio,
                                1.2..=3.5,
                                0.1,
                                2.0,
                            )
                            .show(ui, lang)
                            .any();
                        }
                    }
                    _ => {
                        let mut p_hi_bar = state.cycle_cfg.p_high_pa * 1e-5;
                        if SmartParam::new(
                            "cyc_p_hi",
                            lang.pick("고압측 압력", "High-Side Pressure"),
                            &mut p_hi_bar,
                            2.0..=280.0,
                            2.0,
                            80.0,
                        )
                        .logarithmic(true)
                        .unit(" bar", UnitDomain::PressureBar)
                        .presets(&[
                            PresetChip::new("15 bar", 15.0),
                            PresetChip::new("80 bar", 80.0),
                            PresetChip::new("240 bar", 240.0),
                        ])
                        .show(ui, lang)
                        .any()
                        {
                            state.cycle_cfg.p_high_pa = p_hi_bar * 1e5;
                            *changed = true;
                        }
                        let mut p_lo_kpa = state.cycle_cfg.p_low_pa * 1e-3;
                        if SmartParam::new(
                            "cyc_p_lo",
                            lang.pick("저압측 압력", "Low-Side Pressure"),
                            &mut p_lo_kpa,
                            4.0..=2000.0,
                            5.0,
                            10.0,
                        )
                        .logarithmic(true)
                        .unit(" kPa", UnitDomain::PressureKpa)
                        .presets(&[
                            PresetChip::new("10 kPa", 10.0),
                            PresetChip::new("101.3 kPa", 101.325),
                            PresetChip::new("400 kPa", 400.0),
                        ])
                        .show(ui, lang)
                        .any()
                        {
                            state.cycle_cfg.p_low_pa = p_lo_kpa * 1e3;
                            *changed = true;
                        }
                    }
                }

                let mut t_hi_c = state.cycle_cfg.t_high_k - 273.15;
                if SmartParam::new(
                    "cyc_t_hi",
                    lang.pick("최고 / 터빈 입구 온도", "Peak / Turbine Inlet Temp"),
                    &mut t_hi_c,
                    25.0..=2200.0,
                    10.0,
                    520.0,
                )
                .unit(" °C", UnitDomain::TempC)
                .presets(&[
                    PresetChip::new("140°C", 140.0),
                    PresetChip::new("540°C", 540.0),
                    PresetChip::new("1250°C", 1250.0),
                ])
                .show(ui, lang)
                .any()
                {
                    state.cycle_cfg.t_high_k = t_hi_c + 273.15;
                    *changed = true;
                }

                if state.cycle_cfg.kind == CycleKind::Turbojet {
                    *changed |= SmartParam::new(
                        "cyc_mach",
                        lang.pick("비행 마하수 M₀", "Flight Mach M₀"),
                        &mut state.cycle_cfg.flight_mach,
                        0.0..=2.2,
                        0.05,
                        0.82,
                    )
                    .decimals(2)
                    .presets(&[
                        PresetChip::new(lang.pick("0 지상정지", "0 Static"), 0.0),
                        PresetChip::new(lang.pick("0.82 여객순항", "0.82 Cruise"), 0.82),
                        PresetChip::new(lang.pick("1.6 초음속", "1.6 Super"), 1.6),
                    ])
                    .show(ui, lang)
                    .any();
                }

                if state.ux_level == UxLevel::Beginner {
                    let cur_grade =
                        CycleMachineGradePreset::from_eta(state.cycle_cfg.eta_turbine);
                    ui.add_space(3.0);
                    ui.horizontal_wrapped(|ui| {
                        ui.label(
                            RichText::new(lang.pick("기기 등급:", "Machine Grade:"))
                                .size(11.2)
                                .strong(),
                        );
                        ui.label(
                            RichText::new(format!(
                                "= η_t {:.0}% · η_c {:.0}%",
                                state.cycle_cfg.eta_turbine * 100.0,
                                state.cycle_cfg.eta_compressor * 100.0
                            ))
                            .size(10.2)
                            .monospace()
                            .color(Color32::from_rgb(125, 211, 252)),
                        );
                    });
                    ui.horizontal_wrapped(|ui| {
                        for gp in CycleMachineGradePreset::ALL {
                            let active = cur_grade == gp;
                            if ui
                                .selectable_label(active, gp.label(lang))
                                .on_hover_text(gp.whitebox_badge())
                                .clicked()
                                && !active
                            {
                                let (et, ec) = gp.eta_pair();
                                state.cycle_cfg.eta_turbine = et;
                                state.cycle_cfg.eta_compressor = ec;
                                *changed = true;
                            }
                        }
                    });
                } else {
                    *changed |= SmartParam::new(
                        "cyc_eta_t",
                        lang.pick("터빈 등엔트로피 효율 η_t", "Turbine Isentropic η_t"),
                        &mut state.cycle_cfg.eta_turbine,
                        0.50..=1.0,
                        0.01,
                        0.88,
                    )
                    .decimals(2)
                    .show(ui, lang)
                    .any();
                    *changed |= SmartParam::new(
                        "cyc_eta_c",
                        lang.pick("압축기/펌프 효율 η_c", "Compressor/Pump η_c"),
                        &mut state.cycle_cfg.eta_compressor,
                        0.50..=1.0,
                        0.01,
                        0.85,
                    )
                    .decimals(2)
                    .show(ui, lang)
                    .any();
                    if matches!(
                        state.cycle_cfg.kind,
                        CycleKind::Brayton
                            | CycleKind::Stirling
                            | CycleKind::SupercriticalCo2
                            | CycleKind::OrganicRankine
                    ) {
                        *changed |= SmartParam::new(
                            "cyc_regen_eps",
                            lang.pick("재생기 유용도 ε", "Recuperator Effectiveness ε"),
                            &mut state.cycle_cfg.regenerator_effectiveness,
                            0.0..=0.95,
                            0.02,
                            0.78,
                        )
                        .decimals(2)
                        .show(ui, lang)
                        .any();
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
                        *changed |= SmartParam::new(
                            "cyc_sh_k",
                            lang.pick("증발기 과열도", "Superheat"),
                            &mut state.cycle_cfg.superheat_k,
                            0.0..=20.0,
                            0.5,
                            5.0,
                        )
                        .unit(" K", UnitDomain::Dimensionless)
                        .show(ui, lang)
                        .any();
                        *changed |= SmartParam::new(
                            "cyc_sc_k",
                            lang.pick("응축기 과냉도", "Subcooling"),
                            &mut state.cycle_cfg.subcooling_k,
                            0.0..=15.0,
                            0.5,
                            3.0,
                        )
                        .unit(" K", UnitDomain::Dimensionless)
                        .show(ui, lang)
                        .any();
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
                        if state.cycle_cfg.kind == CycleKind::Turbojet {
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
                            state.replace_scene(blade, Some(ThermalPreset3D::JetEngineTurbineBlade));
                            state.target_temp_goal_c = 1120.0;
                        } else if let Some(first_st) = cyc.states.first() {
                            state.push_undo_snapshot();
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
                ui.horizontal_wrapped(|ui| {
                    ui.label(
                        RichText::new(lang.pick(
                            "제2법칙 기기별 엑서지 파괴량 (Exergy Destruction)",
                            "2nd-Law Component Exergy Destruction",
                        ))
                        .strong(),
                    );
                    draw_help_button(ui, &mut state.active_help_topic, HelpTopic::Exergy, lang);
                });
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
                    cols[0].horizontal_wrapped(|ui| {
                        ui.label(
                            RichText::new(lang.pick(
                                "제2법칙 기기별 엑서지 파괴량 (Exergy Destruction)",
                                "2nd-Law Component Exergy Destruction",
                            ))
                            .strong(),
                        );
                        draw_help_button(
                            ui,
                            &mut state.active_help_topic,
                            HelpTopic::Exergy,
                            lang,
                        );
                    });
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
                Color32::from_rgb(248, 113, 113),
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
                Color32::from_rgb(248, 113, 113),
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

    let warnings = match lang {
        Lang::Ko => &cyc.warnings_ko,
        Lang::En => &cyc.warnings_en,
    };
    for w in warnings {
        ui.label(
            RichText::new(format!("⚠ {w}"))
                .size(11.5)
                .color(Color32::from_rgb(251, 191, 36)),
        );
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
                Color32::from_rgb(56, 189, 248),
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

                ui.horizontal_wrapped(|ui| {
                    ui.label(
                        RichText::new(lang.pick("빠른 상태 예시:", "Quick Scenarios:"))
                            .size(10.8)
                            .color(Color32::from_rgb(165, 182, 206)),
                    );
                    if ui
                        .small_button(lang.pick("대기압 포화수(1bar/100°C)", "Boiling Water"))
                        .clicked()
                    {
                        state.eos_fluid = FluidKind::Water;
                        state.eos_pair = FlashPairUi::PT;
                        state.eos_p_bar = 1.01325;
                        state.eos_t_c = 100.0;
                        ch = true;
                    }
                    if ui
                        .small_button(lang.pick("초임계 증기(250bar/560°C)", "Supercritical Steam"))
                        .clicked()
                    {
                        state.eos_fluid = FluidKind::Water;
                        state.eos_pair = FlashPairUi::PT;
                        state.eos_p_bar = 250.0;
                        state.eos_t_c = 560.0;
                        ch = true;
                    }
                    if ui
                        .small_button(lang.pick("냉매 R134a(8bar/35°C)", "R134a Condenser"))
                        .clicked()
                    {
                        state.eos_fluid = FluidKind::R134a;
                        state.eos_pair = FlashPairUi::PT;
                        state.eos_p_bar = 8.0;
                        state.eos_t_c = 35.0;
                        ch = true;
                    }
                });

                if state.eos_pair != FlashPairUi::TX {
                    ch |= SmartParam::new(
                        "eos_p_bar",
                        lang.pick("압력 P", "Pressure P"),
                        &mut state.eos_p_bar,
                        0.05..=300.0,
                        1.0,
                        80.0,
                    )
                    .logarithmic(true)
                    .unit(" bar", UnitDomain::PressureBar)
                    .presets(&[
                        PresetChip::new("1.013 bar", 1.01325),
                        PresetChip::new("10 bar", 10.0),
                        PresetChip::new("80 bar", 80.0),
                        PresetChip::new("240 bar", 240.0),
                    ])
                    .show(ui, lang)
                    .any();
                }
                if matches!(state.eos_pair, FlashPairUi::PT | FlashPairUi::TX) {
                    ch |= SmartParam::new(
                        "eos_t_c",
                        lang.pick("온도 T", "Temperature T"),
                        &mut state.eos_t_c,
                        -180.0..=1500.0,
                        5.0,
                        500.0,
                    )
                    .unit(" °C", UnitDomain::TempC)
                    .presets(&[
                        PresetChip::new("25°C", 25.0),
                        PresetChip::new("100°C", 100.0),
                        PresetChip::new("500°C", 500.0),
                    ])
                    .show(ui, lang)
                    .any();
                }
                if state.eos_pair == FlashPairUi::PH {
                    ch |= SmartParam::new(
                        "eos_h_kj",
                        lang.pick("비엔탈피 h", "Enthalpy h"),
                        &mut state.eos_h_kj,
                        -200.0..=4200.0,
                        25.0,
                        3399.0,
                    )
                    .unit(" kJ/kg", UnitDomain::Dimensionless)
                    .show(ui, lang)
                    .any();
                }
                if state.eos_pair == FlashPairUi::PS {
                    ch |= SmartParam::new(
                        "eos_s_kj",
                        lang.pick("비엔트로피 s", "Entropy s"),
                        &mut state.eos_s_kj,
                        0.0..=10.5,
                        0.1,
                        6.72,
                    )
                    .unit(" kJ/kg·K", UnitDomain::Dimensionless)
                    .show(ui, lang)
                    .any();
                }
                if matches!(state.eos_pair, FlashPairUi::PX | FlashPairUi::TX) {
                    ch |= SmartParam::new(
                        "eos_qual_x",
                        lang.pick("건도 x", "Vapor Quality x"),
                        &mut state.eos_quality,
                        0.0..=1.0,
                        0.05,
                        0.5,
                    )
                    .decimals(2)
                    .show(ui, lang)
                    .any();
                }
                if ch {
                    state.update_eos();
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
                            ui.label(lang.pick("cp / Z / 음속 a", "cp / Z / sound speed a"));
                            ui.monospace(format!(
                                "{:.1} J/kg·K / Z={:.3} / {:.1} m/s",
                                st.cp_j_kg_k, st.z_factor, st.sound_speed_m_s
                            ));
                            ui.end_row();
                            ui.label(lang.pick("점성계수 μ / 열전도도 k / Pr", "Viscosity μ / conductivity k / Pr"));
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
                    SmartParam::new(
                        "eos_conv_v",
                        lang.pick("유속 V", "Flow Velocity V"),
                        &mut state.conv_vel_m_s,
                        0.0..=30.0,
                        0.5,
                        2.5,
                    )
                    .unit(" m/s", UnitDomain::VelocityMs)
                    .show(ui, lang);
                    ui.checkbox(&mut state.conv_pipe, lang.pick("관내 유동", "Pipe"));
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
                ui.horizontal_wrapped(|ui| {
                    ui.heading(lang.pick(
                        "↺ 열교환기 설계기 (ε-NTU & LMTD)",
                        "↺ Heat Exchanger Designer (ε-NTU & LMTD)",
                    ));
                    draw_help_button(
                        ui,
                        &mut state.active_help_topic,
                        HelpTopic::HeatExchangerNtu,
                        lang,
                    );
                });
                let mut ch = false;
                ui.horizontal_wrapped(|ui| {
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
                    if ui
                        .small_button(lang.pick("서버 판형수냉", "Plate Liquid HX"))
                        .clicked()
                    {
                        state.hx_spec.arrangement = HxFlowArrangement::CounterFlow;
                        state.hx_spec.t_hot_in_k = 338.15;
                        state.hx_spec.t_cold_in_k = 295.15;
                        state.hx_spec.u_overall_w_m2_k = 2800.0;
                        state.hx_spec.area_m2 = 2.5;
                        ch = true;
                    }
                    if ui
                        .small_button(lang.pick("차량 라디에이터", "Auto Radiator"))
                        .clicked()
                    {
                        state.hx_spec.arrangement = HxFlowArrangement::CrossFlowUnmixed;
                        state.hx_spec.t_hot_in_k = 368.15;
                        state.hx_spec.t_cold_in_k = 308.15;
                        state.hx_spec.u_overall_w_m2_k = 185.0;
                        state.hx_spec.area_m2 = 6.2;
                        ch = true;
                    }
                });

                let mut thi = state.hx_spec.t_hot_in_k - 273.15;
                if SmartParam::new(
                    "hx_thi",
                    lang.pick("고온유체 입구 T_hot,in", "Hot Inlet T_hot,in"),
                    &mut thi,
                    20.0..=600.0,
                    2.0,
                    120.0,
                )
                .unit(" °C", UnitDomain::TempC)
                .show(ui, lang)
                .any()
                {
                    state.hx_spec.t_hot_in_k = thi + 273.15;
                    ch = true;
                }
                let mut tci = state.hx_spec.t_cold_in_k - 273.15;
                if SmartParam::new(
                    "hx_tci",
                    lang.pick("저온유체 입구 T_cold,in", "Cold Inlet T_cold,in"),
                    &mut tci,
                    -30.0..=300.0,
                    2.0,
                    20.0,
                )
                .unit(" °C", UnitDomain::TempC)
                .show(ui, lang)
                .any()
                {
                    state.hx_spec.t_cold_in_k = tci + 273.15;
                    ch = true;
                }
                ch |= SmartParam::new(
                    "hx_mhot",
                    lang.pick("고온측 유량 m_hot", "Hot Mass Flow"),
                    &mut state.hx_spec.m_dot_hot_kg_s,
                    0.05..=50.0,
                    0.2,
                    1.5,
                )
                .unit(" kg/s", UnitDomain::Dimensionless)
                .show(ui, lang)
                .any();
                ch |= SmartParam::new(
                    "hx_mcold",
                    lang.pick("저온측 유량 m_cold", "Cold Mass Flow"),
                    &mut state.hx_spec.m_dot_cold_kg_s,
                    0.05..=50.0,
                    0.2,
                    2.0,
                )
                .unit(" kg/s", UnitDomain::Dimensionless)
                .show(ui, lang)
                .any();
                ch |= SmartParam::new(
                    "hx_u_val",
                    lang.pick("총괄열전달계수 U", "Overall U"),
                    &mut state.hx_spec.u_overall_w_m2_k,
                    15.0..=6000.0,
                    25.0,
                    450.0,
                )
                .logarithmic(true)
                .unit(" W/m²K", UnitDomain::ConvectionH)
                .presets(&[
                    PresetChip::new(lang.pick("65 기체-기체", "65 Gas-Gas"), 65.0),
                    PresetChip::new(lang.pick("450 관형", "450 Shell"), 450.0),
                    PresetChip::new(lang.pick("2800 판형수냉", "2800 Plate"), 2800.0),
                ])
                .show(ui, lang)
                .any();
                ch |= SmartParam::new(
                    "hx_area",
                    lang.pick("전열 면적 A", "Heat Transfer Area A"),
                    &mut state.hx_spec.area_m2,
                    0.2..=200.0,
                    0.5,
                    8.0,
                )
                .unit(" m²", UnitDomain::Dimensionless)
                .show(ui, lang)
                .any();

                if ch {
                    state.hx_result = solve_heat_exchanger(&state.hx_spec);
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
                        "❄ ASHRAE 습공기선도 & 공조(HVAC) 냉각·제습 코일",
                        "❄ ASHRAE Psychrometrics & HVAC Cooling/Dehumidification Coil",
                    ));
                    draw_help_button(
                        ui,
                        &mut state.active_help_topic,
                        HelpTopic::PsychroHvac,
                        lang,
                    );
                    let c = &state.psychro_coil;
                    let comfort_badge = if c.outlet.in_ashrae55_comfort {
                        RichText::new(lang.pick(
                            "● 급기: ASHRAE 55 쾌적영역 만족",
                            "● Supply: Within ASHRAE 55 Comfort Zone",
                        ))
                        .color(Color32::from_rgb(74, 222, 128))
                        .strong()
                    } else {
                        RichText::new(lang.pick(
                            "● 급기: ASHRAE 55 쾌적영역 외",
                            "● Supply: Outside ASHRAE 55 Comfort Zone",
                        ))
                        .color(Color32::from_rgb(251, 191, 36))
                    };
                    ui.label(comfort_badge);
                });

                let mut ch = false;
                let render_p_inputs = |ui: &mut Ui, state: &mut AppState, ch: &mut bool| {
                    ui.horizontal_wrapped(|ui| {
                        ui.label(
                            RichText::new(lang.pick("기후 시나리오:", "Climate Preset:"))
                                .size(10.8)
                                .color(Color32::from_rgb(165, 182, 206)),
                        );
                        if ui
                            .small_button(lang.pick("폭염외기(35°C/68%)", "Summer Peak"))
                            .clicked()
                        {
                            state.psychro_tdb_c = 35.0;
                            state.psychro_rh_pct = 68.0;
                            state.psychro_t_coil_c = 10.0;
                            *ch = true;
                        }
                        if ui
                            .small_button(lang.pick("장마철(29°C/88%)", "Monsoon Humid"))
                            .clicked()
                        {
                            state.psychro_tdb_c = 29.0;
                            state.psychro_rh_pct = 88.0;
                            state.psychro_t_coil_c = 9.0;
                            *ch = true;
                        }
                        if ui
                            .small_button(lang.pick("데이터센터(28°C/48%)", "Data Center"))
                            .clicked()
                        {
                            state.psychro_tdb_c = 28.0;
                            state.psychro_rh_pct = 48.0;
                            state.psychro_t_coil_c = 14.0;
                            *ch = true;
                        }
                    });

                    if state.ux_level == UxLevel::Beginner {
                        let area_ch = SmartParam::new(
                            "hvac_room_area",
                            lang.pick("실내 면적 (m² / 평)", "Room Area (m²)"),
                            &mut state.hvac_room_area_m2,
                            10.0..=250.0,
                            1.0,
                            33.0,
                        )
                        .unit(" m²", UnitDomain::Dimensionless)
                        .presets(&[
                            PresetChip::new(lang.pick("20m²(6평)", "20 m²"), 20.0),
                            PresetChip::new(lang.pick("33m²(10평)", "33 m²"), 33.0),
                            PresetChip::new(lang.pick("66m²(20평)", "66 m²"), 66.0),
                            PresetChip::new(lang.pick("130m²(40평)", "130 m²"), 130.0),
                        ])
                        .show(ui, lang)
                        .any();
                        let tgt_ch = SmartParam::new(
                            "hvac_target_t",
                            lang.pick("희망 실내 온도", "Target Indoor Temp"),
                            &mut state.hvac_target_c,
                            18.0..=28.0,
                            0.5,
                            24.0,
                        )
                        .unit(" °C", UnitDomain::TempC)
                        .safe_zone(22.0, 26.0)
                        .show(ui, lang)
                        .any();
                        let target_flow = (state.hvac_room_area_m2 * 0.0024).clamp(0.03, 5.0);
                        if !state.hvac_show_advanced
                            && (state.psychro_flow_m3_s - target_flow).abs() > 1e-4
                        {
                            state.psychro_flow_m3_s = target_flow;
                            *ch = true;
                        }
                        if area_ch || tgt_ch {
                            state.psychro_flow_m3_s = target_flow;
                            state.psychro_t_coil_c =
                                (state.hvac_target_c - 12.0).clamp(6.0, 18.0);
                            *ch = true;
                        }
                    }

                    *ch |= SmartParam::new(
                        "psy_tdb",
                        lang.pick("입구 건구온도 T_db", "Inlet Dry-Bulb T_db"),
                        &mut state.psychro_tdb_c,
                        0.0..=45.0,
                        0.5,
                        32.0,
                    )
                    .unit(" °C", UnitDomain::TempC)
                    .safe_zone(27.0, 35.0)
                    .show(ui, lang)
                    .any();
                    *ch |= SmartParam::new(
                        "psy_rh",
                        lang.pick("입구 상대습도 RH", "Inlet Relative Humidity"),
                        &mut state.psychro_rh_pct,
                        10.0..=100.0,
                        2.0,
                        68.0,
                    )
                    .unit(" %", UnitDomain::Percent)
                    .safe_zone(65.0, 82.0)
                    .show(ui, lang)
                    .any();

                    let show_raw_hvac = state.ux_level == UxLevel::Expert || state.hvac_show_advanced;
                    if state.ux_level == UxLevel::Beginner {
                        ui.checkbox(
                            &mut state.hvac_show_advanced,
                            lang.pick(
                                "세부 공조 파라미터 (ADP · BF · 풍량 m³/s)",
                                "Advanced Coil Params (ADP · BF · m³/s)",
                            ),
                        );
                    }
                    if show_raw_hvac {
                        *ch |= SmartParam::new(
                            "psy_adp",
                            lang.pick("냉각코일 표면온도 ADP", "Coil Surface ADP"),
                            &mut state.psychro_t_coil_c,
                            4.0..=40.0,
                            0.5,
                            11.0,
                        )
                        .unit(" °C", UnitDomain::TempC)
                        .show(ui, lang)
                        .any();
                        *ch |= SmartParam::new(
                            "psy_bf",
                            lang.pick("바이패스 계수 (BF)", "Coil Bypass Factor"),
                            &mut state.psychro_bf,
                            0.05..=0.60,
                            0.02,
                            0.15,
                        )
                        .decimals(2)
                        .show(ui, lang)
                        .any();
                        *ch |= SmartParam::new(
                            "psy_flow",
                            lang.pick("급기 풍량", "Supply Air Flow"),
                            &mut state.psychro_flow_m3_s,
                            0.03..=10.0,
                            0.05,
                            1.2,
                        )
                        .logarithmic(true)
                        .unit(" m³/s", UnitDomain::Dimensionless)
                        .show(ui, lang)
                        .any();
                    }

                    if *ch {
                        state.recompute_psychrometrics();
                    }

                    let c = &state.psychro_coil;
                    if state.ux_level == UxLevel::Beginner {
                        let q_kw = c.q_total_w.abs() * 1e-3;
                        let pyeong = (q_kw / 0.40).max(1.0);
                        let l_day = c.condensate_kg_h.max(0.0) * 24.0;
                        ui.add_space(4.0);
                        egui::Frame::NONE
                            .fill(Color32::from_rgb(16, 30, 44))
                            .stroke(Stroke::new(0.9, Color32::from_rgb(56, 130, 198)))
                            .corner_radius(6.0)
                            .inner_margin(egui::Margin::symmetric(10, 6))
                            .show(ui, |ui| {
                                ui.label(
                                    RichText::new(if lang == Lang::Ko {
                                        format!(
                                            "● 권장 냉방 능력: {q_kw:.2} kW (≈ {pyeong:.0}평형 에어컨)  ·  하루 제습량 ≈ {l_day:.1} L/일"
                                        )
                                    } else {
                                        format!(
                                            "● Est. Cooling Needed: {q_kw:.2} kW  ·  Dehumidification ≈ {l_day:.1} L/day"
                                        )
                                    })
                                    .size(11.6)
                                    .strong()
                                    .color(Color32::from_rgb(125, 211, 252)),
                                );
                            });
                    }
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
    ScrollArea::vertical()
        .auto_shrink([false, false])
        .show(ui, |ui| {
            ui.add(
                egui::Label::new(
                    RichText::new(if state.ux_level == UxLevel::Beginner {
                        lang.pick(
                            "▣ Kreate 3D CAD 연동 · AI 자동화",
                            "▣ Kreate 3D CAD Sync & AI Automation",
                        )
                    } else {
                        lang.pick(
                            "▣ Kreate 3D CAD 실시간 양방향 코디자인 스튜디오 & AI MCP 허브",
                            "▣ Kreate Live 3D CAD Co-Design Studio & AI MCP Hub",
                        )
                    })
                    .size(18.0)
                    .strong(),
                )
                .wrap(),
            );
            ui.add_space(6.0);

            // Card 1: Kreate Live Bridge, Auto-Sync Watch, Contact Detection & Per-Part Thermal Table
            egui::Frame::group(ui.style()).show(ui, |ui| {
                ui.set_width(ui.available_width());
                ui.subheading_or_strong(lang.pick(
                    "1. Kreate 실시간 브리지 & 자동 동기화 (bridge.json)",
                    "1. Kreate Live Socket Bridge & Auto-Sync",
                ));
                ui.horizontal_wrapped(|ui| {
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
                            Ok(_) => state.status_toast = state.lang.pick("Kreate 실행취소 완료", "Kreate undo done").into(),
                            Err(e) => state.status_toast = format!("{}: {e}", state.lang.pick("Kreate 실행취소 실패", "Kreate undo failed")),
                        }
                    }
                    if ui
                        .button(lang.pick("↪ 다시실행", "↪ Redo"))
                        .clicked()
                    {
                        match kreate_redo(&ep) {
                            Ok(_) => state.status_toast = state.lang.pick("Kreate 다시실행 완료", "Kreate redo done").into(),
                            Err(e) => state.status_toast = format!("{}: {e}", state.lang.pick("Kreate 다시실행 실패", "Kreate redo failed")),
                        }
                    }
                }
            });

            if let Some(ep) = state.kreate_endpoint.clone() {
                ui.colored_label(
                    Color32::from_rgb(74, 222, 128),
                    if state.lang == Lang::Ko { format!("● Kreate 실행 중 — 127.0.0.1:{} (PID: {:?}, {})", ep.port, ep.pid, ep.source_file.display()) } else { format!("● Kreate running — 127.0.0.1:{} (PID: {:?}, {})", ep.port, ep.pid, ep.source_file.display()) },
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
                            "🔥 고해상도 열화상 GLB Kreate에 임포트",
                            "🔥 Import Per-Vertex Thermal GLB to Kreate",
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
                                    state.status_toast = if state.lang == Lang::Ko { format!("Kreate에 고해상도 열화상 GLB를 임포트했습니다! ({})", p.display()) } else { format!("Imported the thermal GLB into Kreate ({})", p.display()) };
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
                                    state.status_toast = if state.lang == Lang::Ko { format!("Kreate에 핫스팟({:.1}°C) 3D 마커 핀을 생성했습니다!", sol.t_max_k - 273.15) } else { format!("Placed a hotspot marker ({:.1}°C) in Kreate", sol.t_max_k - 273.15) };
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
                                        state.lang.pick("Kreate 오브젝트 재질에 열분포 색상을 적용했습니다!", "Applied the temperature colours to the Kreate objects").into();
                                }
                                Err(e) => state.status_toast = e,
                            }
                        }
                    }
                    if ui
                        .button(lang.pick(
                            "🌊 CFD·열흐름 유선 GLB Kreate 전송",
                            "🌊 Push CFD & Flux Streamlines to Kreate",
                        ))
                        .on_hover_text(lang.pick(
                            "3D 공랭 CFD 유선 및 열유속 스트림튜브를 컬러 GLB로 변환해 Kreate 뷰포트에 겹쳐 표시합니다",
                            "Exports 3D CFD velocity & heat-flux streamtubes as colored GLB directly into Kreate",
                        ))
                        .clicked()
                    {
                        if let Some(ref sol) = state.solution_3d {
                            match push_flow_overlay_to_kreate(&ep, sol, true, true) {
                                Ok((p, n_lines, _)) => {
                                    state.status_toast = if state.lang == Lang::Ko { format!("Kreate에 3D 유선 오버레이({n_lines}가닥)를 임포트했습니다! ({})", p.display()) } else { format!("Imported {n_lines} streamlines into Kreate ({})", p.display()) };
                                }
                                Err(e) => state.status_toast = e,
                            }
                        }
                    }
                    if ui
                        .button(lang.pick(
                            "◆ 3D SIMP 위상최적화 메쉬 전송",
                            "◆ Push 3D SIMP Topology Mesh",
                        ))
                        .on_hover_text(lang.pick(
                            "상용 CAE 스튜디오에서 생성한 3D SIMP 유기 전열 형상을 온도 컬러맵 GLB로 Kreate에 직접 임포트합니다",
                            "Imports the 3D SIMP organic topology mesh (temperature-colored GLB) straight into Kreate",
                        ))
                        .clicked()
                    {
                        if let Some(ref tr) = state.cae.topo_result {
                            match push_topology_to_kreate(&ep, tr, state.colormap) {
                                Ok((p, _)) => {
                                    state.status_toast = if state.lang == Lang::Ko { format!("3D SIMP 위상최적화 유기 형상을 Kreate에 임포트했습니다! ({})", p.display()) } else { format!("Imported the 3D SIMP shape into Kreate ({})", p.display()) };
                                }
                                Err(e) => state.status_toast = e,
                            }
                        } else {
                            state.status_toast =
                                state.lang.pick("먼저 [상용 CAE · 최적화] 탭에서 3D SIMP 위상최적화를 실행해 주세요.", "Run the 3D SIMP topology optimisation in the [Commercial CAE] tab first.").into();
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
                    ScrollArea::horizontal()
                        .id_salt("kreate_obj_hscroll")
                        .show(ui, |ui| {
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
                                    draw_categorized_material_combo(
                                        ui,
                                        ("kreate_mat", idx),
                                        155.0,
                                        &mut entry.material,
                                        false,
                                        lang,
                                    );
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
                    ScrollArea::horizontal()
                        .id_salt("kreate_contacts_hscroll")
                        .show(ui, |ui| {
                            egui::Grid::new("kreate_contacts_grid")
                                .striped(true)
                                .show(ui, |ui| {
                                    ui.strong("Part A");
                                    ui.strong("Part B");
                                    ui.strong(lang.pick("상태", "Status"));
                                    ui.strong(lang.pick("겹침 깊이 [mm]", "Overlap [mm]"));
                                    ui.end_row();
                                    for c in &state.kreate_contacts {
                                        ui.label(&c.body_a);
                                        ui.label(&c.body_b);
                                        let col = if c.contact_kind == "touching" {
                                            Color32::from_rgb(74, 222, 128)
                                        } else {
                                            Color32::from_rgb(251, 146, 60)
                                        };
                                        ui.colored_label(col, &c.contact_kind);
                                        ui.monospace(format!("{:.3}", c.overlap_depth_m * 1e3));
                                        ui.end_row();
                                    }
                                });
                        });
                }
            } else {
                ui.label(lang.pick(
                    "현재 이 PC에서 실행 중인 Kreate 소켓(bridge.json)이 감지되지 않았습니다. Kreate 앱을 켜거나 아래의 [.kreate 파일 직접 열기] 또는 [원격·모바일 실시간 협업 세션]으로 즉시 연동할 수 있습니다.",
                    "No local Kreate socket (bridge.json) detected. Launch Kreate locally, open a .kreate file directly below, or join a live Kreate Collaborative Session over LAN/Wi-Fi.",
                ));
            }

            ui.add_space(6.0);
            ui.horizontal_wrapped(|ui| {
                #[cfg(not(target_os = "android"))]
                if ui
                    .button(lang.pick(
                        "📂 .kreate / GLB / 3MF 파일 직접 열기 (오프라인)",
                        "📂 Open .kreate / GLB / 3MF File Directly (Offline)",
                    ))
                    .clicked()
                {
                    if let Some(path) = rfd::FileDialog::new()
                        .add_filter(
                            "Kreate & 3D CAD",
                            CAD_EXTENSIONS,
                        )
                        .pick_file()
                    {
                        state.load_mesh_file(&path);
                    }
                }
                #[cfg(target_os = "android")]
                if ui
                    .button(lang.pick(
                        "📂 .kreate / GLB / STEP 파일 열기",
                        "📂 Open .kreate / GLB / STEP",
                    ))
                    .clicked()
                {
                    if !crate::android_bridge::request_open_mesh_file() {
                        state.status_toast = state.lang.pick("Android 파일 피커를 열 수 없습니다.", "Cannot open the Android file picker.").into();
                    }
                }
            });
        });

        ui.add_space(8.0);

        // Card 1.5: Kreate Remote & Mobile Collaborative Session (`kreate-collab` TCP 7878)
        egui::Frame::group(ui.style()).show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.subheading_or_strong(lang.pick(
                "🌐 Kreate 원격 · 모바일 실시간 협업 세션 (kreate-collab · TCP 7878)",
                "🌐 Kreate Remote & Mobile Live Session (kreate-collab · TCP 7878)",
            ));
            ui.horizontal_wrapped(|ui| {
                if let Some(ref link) = state.kreate_collab_link {
                    let (col, txt) = if link.is_live() {
                        (
                            Color32::from_rgb(74, 222, 128),
                            if state.lang == Lang::Ko { format!("● LIVE ({} · {}명 · 편집 #{})", link.address(), link.peers(), link.edits()) } else { format!("● LIVE ({} · {} peers · edit #{})", link.address(), link.peers(), link.edits()) },
                        )
                    } else {
                        (
                            Color32::from_rgb(250, 204, 21),
                            format!("⏳ {} ({})", state.lang.pick("연결 중", "Connecting"), link.address()),
                        )
                    };
                    ui.colored_label(col, txt);
                }
            });
            ui.label(
                RichText::new(lang.pick(
                    "다른 PC 또는 Android 모바일 KThermo에서 Kreate 공유 세션(kreate-relay)에 접속해, CAD 수정 사항을 KSZ1 델타 패치로 실시간 동기화합니다.",
                    "Connect from another PC or Android mobile KThermo to a Kreate shared session (kreate-relay) for real-time KSZ1 delta geometry sync.",
                ))
                .size(11.5)
                .color(Color32::from_rgb(156, 163, 175)),
            );
            ui.add_space(4.0);
            ui.horizontal_wrapped(|ui| {
                ui.horizontal(|ui| {
                    ui.label(lang.pick("세션 주소:", "Address:"));
                    ui.add(
                        egui::TextEdit::singleline(&mut state.kreate_collab_address)
                            .desired_width(155.0)
                            .hint_text("192.168.0.10:7878"),
                    );
                });
                ui.horizontal(|ui| {
                    ui.label(lang.pick("룸:", "Room:"));
                    ui.add(
                        egui::TextEdit::singleline(&mut state.kreate_collab_room)
                            .desired_width(64.0)
                            .hint_text("main"),
                    );
                });
                ui.horizontal(|ui| {
                    ui.label(lang.pick("세션 키:", "Key:"));
                    ui.add(
                        egui::TextEdit::singleline(&mut state.kreate_collab_key)
                            .desired_width(130.0)
                            .password(true)
                            .hint_text(lang.pick("공유 키 (선택)", "Session Key")),
                    );
                });
            });
            ui.add_space(4.0);
            ui.horizontal_wrapped(|ui| {
                let connected = state.kreate_collab_link.is_some();
                if !connected {
                    if ui
                        .add(
                            egui::Button::new(
                                RichText::new(lang.pick("🔗 세션 연결", "🔗 Connect Session"))
                                    .color(Color32::WHITE),
                            )
                            .fill(Color32::from_rgb(37, 99, 235)),
                        )
                        .clicked()
                    {
                        let link = KreateSessionLink::with_room(
                            &state.kreate_collab_address,
                            &state.kreate_collab_room,
                            &state.kreate_collab_key,
                        );
                        state.kreate_collab_status =
                            format!("⏳ {}: {}", state.lang.pick("연결 시도 중", "Connecting to"), link.address());
                        state.kreate_collab_link = Some(link);
                    }
                } else {
                    if ui
                        .add(
                            egui::Button::new(
                                RichText::new(lang.pick("🔌 연결 해제", "🔌 Disconnect"))
                                    .color(Color32::WHITE),
                            )
                            .fill(Color32::from_rgb(185, 28, 28)),
                        )
                        .clicked()
                    {
                        state.kreate_collab_link = None;
                        state.kreate_collab_status = state.lang.pick("연결 해제됨", "Disconnected").into();
                    }
                    if ui
                        .button(lang.pick(
                            "📥 지금 씬 가져와 3D 열해석",
                            "📥 Pull Session Scene & Solve 3D",
                        ))
                        .clicked()
                    {
                        state.apply_kreate_collab_scene(true);
                        state.tab = WorkspaceTab::Thermal3D;
                    }
                }
                ui.checkbox(
                    &mut state.kreate_collab_auto_solve,
                    lang.pick("⚡ 편집 수신 시 자동 재해석", "⚡ Auto-Solve on Live Edit"),
                );
            });
            if !state.kreate_collab_status.is_empty() {
                ui.add_space(2.0);
                ui.monospace(&state.kreate_collab_status);
            }
        });

        ui.add_space(8.0);

        // Card 2: Parametric Thermal CAD Assembly Generators -> Kreate Live Push & KThermo Solve
        let is_narrow = ui.available_width() < 760.0;
        egui::Frame::group(ui.style()).show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.subheading_or_strong(lang.pick(
                "2. 파라메트릭 열설계 3D CAD 어셈블리 생성기 (KThermo 해석 ↔ Kreate 즉시 생성)",
                "2. Parametric Thermal CAD Assembly Generators (Simulate in KThermo ↔ Push to Kreate)",
            ));
            ui.add_space(4.0);

            let render_gen_heatsink = |ui: &mut Ui, state: &mut AppState| {
                egui::Frame::group(ui.style()).show(ui, |ui| {
                    ui.set_width(ui.available_width());
                    ui.strong(lang.pick("🔥 CPU 핀 방열판", "🔥 CPU Finned Heatsink"));
                    ui.add(
                        egui::Label::new(
                            RichText::new(format!(
                                "{} fins | H={:.0}mm | {:.0}W | {:?}",
                                state.heatsink_params.fin_count,
                                state.heatsink_params.fin_height_m * 1e3,
                                state.heatsink_params.heat_load_w,
                                state.heatsink_params.material
                            ))
                            .monospace(),
                        )
                        .wrap(),
                    );
                    ui.add_space(4.0);
                    ui.horizontal_wrapped(|ui| {
                        if ui.button(lang.pick("▶ 3D 해석", "▶ Solve 3D")).clicked() {
                            state.select_3d_preset(ThermalPreset3D::CpuFinnedHeatsink);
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
                                            state.lang.pick("Kreate에 파라메트릭 방열판을 생성했습니다!", "Created the parametric heatsink in Kreate").into();
                                    }
                                    Err(e) => state.status_toast = e,
                                }
                            } else {
                                state.status_toast =
                                    state.lang.pick("실행 중인 Kreate가 없습니다. Kreate를 먼저 실행하세요.", "Kreate is not running. Start Kreate first.").into();
                            }
                        }
                    });
                });
            };

            let render_gen_battery = |ui: &mut Ui, state: &mut AppState| {
                egui::Frame::group(ui.style()).show(ui, |ui| {
                    ui.set_width(ui.available_width());
                    ui.strong(lang.pick(
                        "⚡ EV 배터리 + 수냉 콜드플레이트",
                        "⚡ EV Battery + Liquid Cold-Plate",
                    ));
                    ui.horizontal_wrapped(|ui| {
                        ui.add(
                            egui::DragValue::new(&mut state.battery_spec.rows)
                                .range(1..=6)
                                .prefix(lang.pick("행=", "rows=")),
                        );
                        ui.add(
                            egui::DragValue::new(&mut state.battery_spec.cols)
                                .range(1..=6)
                                .prefix(lang.pick("열=", "cols=")),
                        );
                        ui.add(
                            egui::DragValue::new(&mut state.battery_spec.heat_per_cell_w)
                                .range(1.0..=50.0)
                                .suffix(lang.pick(" W/셀", " W/cell")),
                        );
                    });
                    let mut cool_c = state.battery_spec.coolant_temp_k - 273.15;
                    if ui
                        .add(
                            Slider::new(&mut cool_c, 5.0..=45.0)
                                .text(lang.pick("냉각수 °C", "Coolant °C")),
                        )
                        .changed()
                    {
                        state.battery_spec.coolant_temp_k = cool_c + 273.15;
                    }
                    ui.add_space(4.0);
                    ui.horizontal_wrapped(|ui| {
                        if ui.button(lang.pick("▶ 3D 해석", "▶ Solve 3D")).clicked() {
                            let preset = ThermalPreset3D::BatteryPackCooling;
                            let scene =
                                ThermalScene3D::from_battery_coldplate(&state.battery_spec);
                            state.replace_scene(scene, Some(preset));
                            state.target_temp_goal_c = preset.default_target_temp_c();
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
                                        state.status_toast = if state.lang == Lang::Ko { format!("Kreate에 {}×{} 배터리 팩 + 수냉 콜드플레이트·매니폴드를 생성했습니다!", state.battery_spec.rows, state.battery_spec.cols) } else { format!("Created a {}×{} battery pack with cold plate and manifold in Kreate", state.battery_spec.rows, state.battery_spec.cols) };
                                    }
                                    Err(e) => state.status_toast = e,
                                }
                            } else {
                                state.status_toast =
                                    state.lang.pick("실행 중인 Kreate가 없습니다. Kreate를 먼저 실행하세요.", "Kreate is not running. Start Kreate first.").into();
                            }
                        }
                    });
                });
            };

            let render_gen_hx = |ui: &mut Ui, state: &mut AppState| {
                egui::Frame::group(ui.style()).show(ui, |ui| {
                    ui.set_width(ui.available_width());
                    ui.strong(lang.pick(
                        "🔄 다관식 열교환기 (Shell & Tube)",
                        "🔄 Shell-and-Tube Heat Exchanger",
                    ));
                    ui.add(
                        egui::Label::new(
                            RichText::new(format!(
                                "Q={:.1} kW | A={:.1} m² | ε={:.0}%",
                                state.hx_result.q_dot_w * 1e-3,
                                state.hx_spec.area_m2,
                                state.hx_result.effectiveness * 100.0
                            ))
                            .monospace(),
                        )
                        .wrap(),
                    );
                    ui.add(
                        egui::Label::new(
                            RichText::new(format!(
                                "LMTD={:.1}K | Hot {:.0}°C→{:.0}°C",
                                state.hx_result.lmtd_k,
                                state.hx_spec.t_hot_in_k - 273.15,
                                state.hx_result.t_hot_out_k - 273.15
                            ))
                            .monospace(),
                        )
                        .wrap(),
                    );
                    ui.add_space(4.0);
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
                                        state.status_toast = if state.lang == Lang::Ko { format!("Kreate에 {:.1} kW 다관식 열교환기(쉘+7튜브+4노즐)를 생성했습니다!", state.hx_result.q_dot_w * 1e-3) } else { format!("Created a {:.1} kW shell-and-tube heat exchanger in Kreate", state.hx_result.q_dot_w * 1e-3) };
                                    }
                                    Err(e) => state.status_toast = e,
                                }
                            } else {
                                state.status_toast =
                                    state.lang.pick("실행 중인 Kreate가 없습니다. Kreate를 먼저 실행하세요.", "Kreate is not running. Start Kreate first.").into();
                            }
                        }
                    });
                });
            };

            if is_narrow {
                render_gen_heatsink(ui, state);
                ui.add_space(6.0);
                render_gen_battery(ui, state);
                ui.add_space(6.0);
                render_gen_hx(ui, state);
            } else {
                ui.columns(3, |cols| {
                    render_gen_heatsink(&mut cols[0], state);
                    render_gen_battery(&mut cols[1], state);
                    render_gen_hx(&mut cols[2], state);
                });
            }
        });

        ui.add_space(8.0);

        // Card 3: 1-Click AI Assistant MCP Registration
        egui::Frame::group(ui.style()).show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.subheading_or_strong(lang.pick(
                "3. AI 코딩·설계 어시스턴트 MCP 서버 원클릭 등록 (kreate-mcp 동시 사용)",
                "3. 1-Click MCP Server Registration (Works side-by-side with kreate-mcp)",
            ));
            let mcp_path = locate_sibling_mcp_binary()
                .unwrap_or_else(|| PathBuf::from("kthermo-mcp"));
            ui.add(
                egui::Label::new(RichText::new(format!("MCP Binary: {}", mcp_path.display())).monospace())
                    .wrap(),
            );

            ScrollArea::horizontal()
                .id_salt("mcp_apps_hscroll")
                .show(ui, |ui| {
                    egui::Grid::new("mcp_apps_grid").striped(true).show(ui, |ui| {
                        for app in AiClientApp::ALL {
                            ui.strong(app.name());
                            let st = app.status(&mcp_path);
                            let badge = match st {
                                ConnectStatus::Connected => {
                                    RichText::new(lang.pick("연결됨", "Connected"))
                                        .color(Color32::from_rgb(74, 222, 128))
                                }
                                ConnectStatus::Ready => {
                                    RichText::new(lang.pick("설치 감지됨", "Installed"))
                                        .color(Color32::from_rgb(250, 204, 21))
                                }
                                ConnectStatus::Absent => {
                                    RichText::new(lang.pick("미설치/수동", "Not Found"))
                                        .color(Color32::GRAY)
                                }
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
                });

            ui.add_space(6.0);
            ui.add(
                egui::Label::new(lang.pick(
                    "제공되는 39개 MCP 도구: fluid_state, estimate_convection, solve_cycle (10종), parametric_cycle_sweep, psychrometric_state, design_heat_exchanger, optimize_heatsink, optimize_3d_heatsink_loop, solve_3d_thermal, run_cfd_3d_navier_stokes, run_s2s_radiation, run_battery_thermal_runaway, run_pareto_optimization, run_monte_carlo_uq, run_topology_optimization, export_cae_artifacts, import_cad_inspect (.kreate/GLB/3MF/STEP/STL), pull_kreate_and_solve, detect_kreate_thermal_contacts, push_heatsink_to_kreate, push_battery_coldplate_to_kreate, push_heat_exchanger_to_kreate, push_thermal_overlay_to_kreate, push_topology_to_kreate, push_flow_overlay_to_kreate 등",
                    "39 MCP Tools: fluid_state, estimate_convection, solve_cycle (10 cycles), parametric_cycle_sweep, psychrometric_state, design_heat_exchanger, optimize_heatsink, solve_3d_thermal, run_cfd_3d_navier_stokes, run_s2s_radiation, run_battery_thermal_runaway, run_pareto_optimization, run_monte_carlo_uq, run_topology_optimization, export_cae_artifacts, import_cad_inspect (.kreate/GLB/3MF/STEP/STL), pull_kreate_and_solve, detect_kreate_thermal_contacts, push_heatsink_to_kreate, push_battery_coldplate_to_kreate, push_heat_exchanger_to_kreate, push_thermal_overlay_to_kreate, push_topology_to_kreate, push_flow_overlay_to_kreate, etc.",
                ))
                .wrap(),
            );
        });
    });
}

trait UiExt {
    fn subheading_or_strong(&mut self, text: &str);
}

impl UiExt for Ui {
    fn subheading_or_strong(&mut self, text: &str) {
        self.add(egui::Label::new(RichText::new(text).size(14.5).strong()).wrap());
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
mod tests {
    use super::*;

    fn wait_idle(st: &mut AppState) {
        let t0 = Instant::now();
        while st.active_job.is_some() || st.preview.is_some() {
            st.poll_async_job();
            st.poll_preview();
            std::thread::yield_now();
            assert!(t0.elapsed().as_secs() < 120, "job never finished");
        }
    }

    /// Every character in a string literal of the app and the core can be drawn: no tofu boxes.
    #[test]
    fn all_literals_have_glyphs() {
        let ctx = egui::Context::default();
        install_korean_fonts_and_theme(&ctx);
        let _ = ctx.run_ui(Default::default(), |_| {});
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
        // `has_glyph` also denies characters of the face that owns the replacement box, so compare
        // what is drawn with the box itself.
        let drawn = |c: char, font: &egui::FontId| {
            let galley =
                ctx.fonts_mut(|f| f.layout_no_wrap(c.to_string(), font.clone(), Color32::WHITE));
            let uv = galley.rows[0].glyphs[0].uv_rect;
            (uv.min, uv.max)
        };
        let mut missing = std::collections::BTreeMap::new();
        for dir in [
            "src",
            "../../crates/kthermo-core/src",
            "../../crates/kthermo-kreate/src",
        ] {
            for e in std::fs::read_dir(root.join(dir)).unwrap() {
                let path = e.unwrap().path();
                if path.extension().is_none_or(|x| x != "rs") {
                    continue;
                }
                let text = std::fs::read_to_string(&path).unwrap();
                for line in text.lines().filter(|l| !l.trim_start().starts_with("//")) {
                    for c in line.chars().filter(|c| !c.is_ascii()) {
                        for font in [
                            egui::FontId::proportional(12.0),
                            egui::FontId::monospace(12.0),
                        ] {
                            if drawn(c, &font) == drawn('\u{10FFFD}', &font) {
                                missing
                                    .entry((c, font.family.to_string()))
                                    .or_insert_with(|| {
                                        format!(
                                            "{}: {}",
                                            path.file_name().unwrap().display(),
                                            line.trim()
                                        )
                                    });
                            }
                        }
                    }
                }
            }
        }
        assert!(missing.is_empty(), "{missing:#?}");
    }

    #[test]
    fn problems_are_highlighted_in_both_languages() {
        for (msg, warn) in [
            ("파일 열기 오류: x", true),
            ("Cannot open the file: x", true),
            ("실행 중인 Kreate가 없습니다.", true),
            ("GLB exported: a.glb", false),
            (
                "준비 완료 — 프리셋을 선택하거나 Kreate와 실시간 연동하세요.",
                false,
            ),
        ] {
            assert_eq!(is_warning_text(msg), warn, "{msg}");
        }
        for lang in [Lang::Ko, Lang::En] {
            let mut st = english();
            st.lang = lang;
            st.run_3d_solver();
            assert!(!is_warning_text(&st.status_toast), "{}", st.status_toast);
        }
    }

    #[test]
    fn switching_the_language_translates_the_status_line() {
        let mut st = AppState::default();
        st.run_3d_solver();
        st.switch_language();
        assert_eq!(
            st.status_toast,
            st.solution_3d.as_ref().unwrap().diagnosis_en
        );
        st.solution_stale = true;
        st.switch_language();
        st.switch_language();
        assert_eq!(st.status_toast, ready_text(Lang::En));
    }

    #[test]
    fn undo_works_right_after_using_a_slider_but_not_while_typing() {
        for (typing, undone) in [(false, true), (true, false)] {
            let mut st = AppState::default();
            st.push_undo_snapshot();
            st.scene_3d.h_conv_w_m2_k += 5.0;
            let before = st.undo_stack.len();
            let ctx = egui::Context::default();
            let (mut x, mut text) = (1.0, String::new());
            for press in [false, true] {
                let mut input = egui::RawInput::default();
                if press {
                    input.modifiers = egui::Modifiers::COMMAND;
                    input.events.push(egui::Event::Key {
                        key: egui::Key::Z,
                        physical_key: None,
                        pressed: true,
                        repeat: false,
                        modifiers: egui::Modifiers::COMMAND,
                    });
                }
                let _ = ctx.run_ui(input, |ui| {
                    let slider = ui.add(egui::Slider::new(&mut x, 0.0..=9.0).show_value(false));
                    let edit = ui.text_edit_singleline(&mut text);
                    if typing { edit } else { slider }.request_focus();
                    if press {
                        handle_shortcuts(ui.ctx(), &mut st);
                    }
                });
            }
            assert_eq!(st.undo_stack.len() < before, undone, "typing: {typing}");
        }
    }

    #[test]
    fn overheating_is_a_warning_in_both_languages() {
        for lang in [Lang::Ko, Lang::En] {
            let mut st = AppState {
                lang,
                ..Default::default()
            };
            st.scene_3d.bodies[0].heat_power_w = 300.0;
            st.run_3d_solver();
            assert!(is_warning_text(&st.status_toast), "{}", st.status_toast);
        }
    }

    fn english() -> AppState {
        AppState {
            lang: Lang::En,
            ..Default::default()
        }
    }

    fn peak_k(st: &AppState) -> f64 {
        st.solution_3d.as_ref().expect("solution").t_max_k
    }

    /// Writes a 20×20×10 mm block as ASCII STL.
    fn block_stl(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("kthermo_ui_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join(name);
        let mesh = TriMesh::box_solid([0.0, 0.0, 0.0], [20.0, 20.0, 10.0]);
        let mut s = String::from("solid part\n");
        for t in &mesh.indices {
            s += "facet normal 0 0 0\nouter loop\n";
            for &i in t {
                let v = mesh.positions[i as usize];
                s += &format!("vertex {} {} {}\n", v[0], v[1], v[2]);
            }
            s += "endloop\nendfacet\n";
        }
        s += "endsolid part\n";
        std::fs::write(&path, s).unwrap();
        path
    }

    #[test]
    fn a_newer_solve_is_not_overwritten_by_an_older_job() {
        let mut st = AppState::default();
        st.scene_3d.h_conv_w_m2_k = 10.0;
        st.start_3d_solver_async();
        st.scene_3d.h_conv_w_m2_k = 900.0;
        assert!(st.run_3d_solver());
        let t = peak_k(&st);
        std::thread::sleep(std::time::Duration::from_millis(400));
        wait_idle(&mut st);
        assert_eq!(peak_k(&st), t);
    }

    #[test]
    fn a_dead_worker_is_reported_and_marks_the_result_outdated() {
        let mut st = english();
        st.spawn_job(
            JobSpec {
                is_solve: true,
                scene_fp: 1,
                label: ("", ""),
                stage: ("", ""),
                start_pct: 0,
            },
            |_| panic!("deliberate test panic"),
        );
        wait_idle(&mut st);
        assert!(st.solution_stale);
        assert!(st.status_toast.contains("internal error"));
    }

    #[test]
    fn autotune_keeps_an_imported_model() {
        let mut st = AppState::default();
        st.load_mesh_file(&block_stl("bracket.stl"));
        wait_idle(&mut st);
        assert!(!st.is_parametric_heatsink());
        st.scene_3d.grid_resolution = 18;
        st.run_goal_driven_autotune();
        wait_idle(&mut st);
        assert_eq!(st.scene_3d.bodies.len(), 1, "CAD model was replaced");
        assert!(matches!(
            st.scene_3d.bodies[0].shape,
            VolumeShape::CustomMesh
        ));
        assert_eq!(st.autotune_candidates.len(), 3);
    }

    #[test]
    fn importing_a_model_is_one_undo_step_and_a_failed_import_none() {
        let mut st = AppState::default();
        let bodies = st.scene_3d.bodies.len();
        st.handle_dropped_file(&block_stl("undo.stl"));
        assert_eq!(st.undo_stack.len(), 1);
        st.handle_dropped_file(std::path::Path::new("/nonexistent/x.stl"));
        assert_eq!(st.undo_stack.len(), 1);
        st.undo_3d();
        assert_eq!(st.scene_3d.bodies.len(), bodies);
        assert!(st.is_parametric_heatsink());
        st.redo_3d();
        assert_eq!(st.scene_3d.bodies.len(), 1);
        assert!(!st.is_parametric_heatsink());
    }

    #[test]
    fn undo_after_a_widget_edit_returns_to_the_scene_before_it() {
        let mut st = AppState::default();
        assert!(st.scene_3d.enable_radiation);
        // Checkboxes and drag values change the scene in place before anyone can react.
        st.scene_3d.enable_radiation = false;
        st.heatsink_params.fin_count += 5;
        st.push_undo_before_edit();
        st.start_3d_solver_async();
        st.undo_3d();
        assert!(st.scene_3d.enable_radiation);
        assert_eq!(
            st.heatsink_params.fin_count,
            HeatsinkParams::default().fin_count
        );
        st.redo_3d();
        assert!(!st.scene_3d.enable_radiation);
    }

    #[test]
    fn a_failed_solve_marks_the_old_result_as_outdated() {
        let mut st = AppState::default();
        st.scene_3d.bodies.clear();
        assert!(!st.run_3d_solver());
        assert!(st.solution_stale);
    }

    #[test]
    fn cancelling_a_solve_marks_the_old_result_as_outdated() {
        let mut st = AppState::default();
        st.scene_3d.h_conv_w_m2_k += 1.0;
        st.start_3d_solver_async();
        st.cancel_active_job();
        assert!(st.active_job.is_none() && st.solution_stale);
        st.scene_3d.h_conv_w_m2_k -= 1.0;
        st.start_3d_solver_async();
        st.cancel_active_job();
        assert!(st.solution_stale);
        assert!(st.run_3d_solver());
        assert!(!st.solution_stale);
    }

    #[test]
    fn a_study_waits_for_the_running_solve() {
        let mut st = AppState::default();
        st.scene_3d.h_conv_w_m2_k = 33.0;
        let before = peak_k(&st);
        st.start_3d_solver_async();
        st.start_rc_network_async();
        wait_idle(&mut st);
        assert_ne!(peak_k(&st), before, "the solve was dropped");
        assert!(st.rc_network.is_some());
    }

    #[test]
    fn results_of_other_inputs_are_dropped_but_a_rerun_keeps_them() {
        let mut st = AppState::default();
        st.start_rc_network_async();
        wait_idle(&mut st);
        assert!(st.rc_network.is_some());
        st.run_3d_solver();
        assert!(st.rc_network.is_some(), "same inputs");
        st.scene_3d.h_conv_w_m2_k *= 2.0;
        st.run_3d_solver();
        assert!(st.rc_network.is_none());
    }

    #[test]
    fn failed_property_and_cycle_solves_do_not_keep_old_numbers() {
        let mut st = AppState::default();
        assert!(st.eos_state.is_some());
        (st.eos_pair, st.eos_p_bar) = (FlashPairUi::PX, 5000.0);
        st.update_eos();
        assert!(st.eos_state.is_none());
    }

    #[test]
    fn dragging_previews_the_newest_value_with_its_heat() {
        let mut st = AppState::default();
        let moving = SmartChange {
            preview_changed: true,
            committed: false,
            ..Default::default()
        };
        for h in [20.0, 60.0, 400.0] {
            st.scene_3d.h_conv_w_m2_k = h;
            st.apply_3d_smart_change(moving);
        }
        wait_idle(&mut st);
        assert!(st.is_preview_solution);
        let sol = st.solution_3d.clone().unwrap();
        // The 14³ grid used before lost the die and showed 25.0 °C whatever the slider said.
        assert!(sol.total_heat_in_w > 0.95 * st.heatsink_params.heat_load_w);
        let preview = peak_k(&st);
        st.apply_3d_smart_change(SmartChange {
            preview_changed: false,
            committed: true,
            ..Default::default()
        });
        wait_idle(&mut st);
        assert!(!st.is_preview_solution);
        assert!((peak_k(&st) - preview).abs() < 0.5);
        assert_eq!(st.undo_stack.len(), 1, "one drag is one undo step");
    }

    #[test]
    fn history_is_bounded_by_count_and_size_but_keeps_the_latest() {
        let st = AppState::default();
        let one = st.scene_snapshot();
        let bytes = one.approx_bytes();
        let mut stack = vec![one.clone(); 40];
        trim_history(&mut stack, 25, usize::MAX);
        assert_eq!(stack.len(), 25);
        trim_history(&mut stack, 25, bytes * 3 + 1);
        assert_eq!(stack.len(), 3);
        trim_history(&mut stack, 25, 1);
        assert_eq!(stack.len(), 1);
    }

    #[test]
    fn a_project_with_a_cad_model_does_not_enable_the_heatsink_wizard() {
        let mut st = AppState::default();
        let native = st.to_project();
        st.load_mesh_file(&block_stl("project.stl"));
        let cad = st.to_project();
        st.load_from_project(native);
        assert!(st.is_parametric_heatsink());
        st.load_from_project(cad);
        assert!(!st.is_parametric_heatsink());
    }

    #[test]
    fn autosave_does_not_overwrite_a_session_still_on_offer() {
        let mut st = AppState::default();
        (st.autosave_enabled, st.has_autosave) = (true, true);
        st.commit_scene();
        assert!(!st.autosave_pending());
        st.push_undo_snapshot();
        assert!(st.autosave_pending());
    }
}
