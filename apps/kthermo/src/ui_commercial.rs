//! Enterprise Commercial CAE Studio UI Module (Phases 1–3):
//! - Sub-tab 1: True 3D Navier-Stokes + Boussinesq Natural Convection, S2S View-Factor Radiosity,
//!   PCB Thermal Via Calculator, Electro-Thermal Joule Heating, EV/ESS Battery Thermal Runaway, DELPHI CTM
//! - Sub-tab 2: NSGA-II Multi-Objective Pareto Frontier, Monte Carlo UQ + Tornado Sensitivity,
//!   3D SIMP Thermal Topology Optimization (with live 3D Preview & Kreate CAD export)
//! - Sub-tab 3: ParaView VTK, FMI 2.0 FMU, Native Approval PDF, FLIR CSV Overlay Error Map,
//!   2D Cut-Plane Contour Slice, Boundary-Snapped Stretched Grid Audit & WGSL GPU Compute Benchmark

use egui::{Color32, Pos2, Rect, RichText, ScrollArea, Stroke, Ui, Vec2};

use kthermo_core::cfd3d::{solve_cfd_3d_navier_stokes, Cfd3DConfig, Cfd3DSolution};
use kthermo_core::cfd_channel::CfdFlowAxis;
use kthermo_core::export_cae::{
    compare_flir_csv, export_fmi2_model, export_pdf_report, export_vtk_volume,
    generate_demo_flir_csv, FlirComparisonResult,
};
use kthermo_core::industry_physics::{
    compute_pcb_effective_k, extract_delphi_ctm, simulate_battery_thermal_runaway,
    solve_joule_heating, BatteryRunawayConfig, BatteryRunawayResult, DelphiCompactModel,
    JouleHeatingResult, JouleHeatingSpec, PcbEffectiveConductivity, PcbViaSpec,
};
use kthermo_core::optimize_uq::{
    pareto_to_heatsink_params, run_monte_carlo_uq, run_pareto_optimization, MonteCarloUqConfig,
    MonteCarloUqResult, ParetoOptConfig, ParetoOptResult,
};
use kthermo_core::post3d::{compute_ab_diff, extract_cut_plane_2d, AbDiffSummary, CutPlaneSlice2D};
use kthermo_core::radiation_s2s::{analyze_scene_s2s_radiation, S2SRadiationResult};
use kthermo_core::reliability::extract_rc_thermal_network;
use kthermo_core::solver3d::ThermalSolution3D;
use kthermo_core::solver_accel::StretchedGrid3D;
use kthermo_core::topology_opt::{run_thermal_topology_opt, TopologyOptConfig, TopologyOptResult};
use kthermo_core::ColormapKind;

use crate::gpu_solver::GpuComputeBenchmark;
use crate::i18n::{Lang, WorkspaceTab};
use crate::renderer3d::{FieldMode3D, PickedBodyFace};
use crate::theme;
use crate::ui::AppState;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CommercialSubTab {
    Multiphysics,
    OptimizeAndTopo,
    InteropAndGpu,
}

/// Consolidated state for all Commercial-Grade CAE tools (Phases 1–3).
pub struct CommercialCaeState {
    pub sub_tab: CommercialSubTab,

    // Phase 1: Post-processing, Face-Click BC, A/B Diff, Stretched Grid, Interop
    pub baseline_solution: Option<std::sync::Arc<ThermalSolution3D>>,
    pub baseline_label: String,
    pub ab_diff: Option<AbDiffSummary>,
    pub show_isosurface: bool,
    pub iso_temp_c: f32,
    pub iso_dirty_gpu: bool,
    pub face_pick_mode: bool,
    pub picked_face: Option<PickedBodyFace>,
    pub quick_bc_kind_idx: usize,
    pub quick_bc_val: f64,
    pub cut_plane_2d: Option<CutPlaneSlice2D>,
    pub cut_plane_axis: usize,
    pub cut_plane_frac: f32,
    pub flir_result: Option<FlirComparisonResult>,
    pub pdf_doc_id: String,
    pub pdf_engineer: String,
    pub stretched_grid_info: Option<(usize, usize, usize, f32)>,

    // Phase 2: 3D NS CFD, S2S Radiation, PCB, Joule, Battery Runaway, DELPHI
    pub cfd3d_cfg: Cfd3DConfig,
    pub cfd3d_result: Option<Cfd3DSolution>,
    pub cfd3d_dirty_gpu: bool,
    pub s2s_result: Option<S2SRadiationResult>,
    pub pcb_spec: PcbViaSpec,
    pub pcb_result: Option<PcbEffectiveConductivity>,
    pub joule_spec: JouleHeatingSpec,
    pub joule_result: Option<JouleHeatingResult>,
    pub battery_cfg: BatteryRunawayConfig,
    pub battery_result: Option<BatteryRunawayResult>,
    /// Playback time [s] on the EV runaway timeline (`None` = show the final state).
    pub battery_play_t: Option<f64>,
    pub battery_playing: bool,
    pub battery_last_tick: Option<std::time::Instant>,
    pub delphi_ctm: Option<DelphiCompactModel>,

    // Phase 3: Pareto, Monte Carlo UQ, SIMP Topology Opt, WGSL GPU Compute
    pub pareto_cfg: ParetoOptConfig,
    pub pareto_result: Option<ParetoOptResult>,
    pub uq_cfg: MonteCarloUqConfig,
    pub uq_result: Option<MonteCarloUqResult>,
    pub topo_cfg: TopologyOptConfig,
    pub topo_result: Option<TopologyOptResult>,
    pub topo_preview_active: bool,
    pub topo_dirty_gpu: bool,
    pub gpu_bench_requested: bool,
    pub gpu_bench_dims: [u32; 3],
    pub gpu_bench_iters: u32,
    pub gpu_bench_result: Option<GpuComputeBenchmark>,
}

impl Default for CommercialCaeState {
    fn default() -> Self {
        let pcb_spec = PcbViaSpec::default();
        let pcb_result = Some(compute_pcb_effective_k(&pcb_spec));
        let joule_spec = JouleHeatingSpec::default();
        let joule_result = Some(solve_joule_heating(&joule_spec));
        Self {
            sub_tab: CommercialSubTab::OptimizeAndTopo,
            baseline_solution: None,
            baseline_label: "Baseline A".into(),
            ab_diff: None,
            show_isosurface: false,
            iso_temp_c: 55.0,
            iso_dirty_gpu: false,
            face_pick_mode: false,
            picked_face: None,
            quick_bc_kind_idx: 0,
            quick_bc_val: 15_000.0,
            cut_plane_2d: None,
            cut_plane_axis: 2,
            cut_plane_frac: 0.25,
            flir_result: None,
            pdf_doc_id: "KT-2026-001".into(),
            pdf_engineer: "Thermal Lead".into(),
            stretched_grid_info: None,
            cfd3d_cfg: Cfd3DConfig::default(),
            cfd3d_result: None,
            cfd3d_dirty_gpu: false,
            s2s_result: None,
            pcb_spec,
            pcb_result,
            joule_spec,
            joule_result,
            battery_cfg: BatteryRunawayConfig::default(),
            battery_result: None,
            battery_play_t: None,
            battery_playing: false,
            battery_last_tick: None,
            delphi_ctm: None,
            pareto_cfg: ParetoOptConfig::default(),
            pareto_result: None,
            uq_cfg: MonteCarloUqConfig::default(),
            uq_result: None,
            topo_cfg: TopologyOptConfig::default(),
            topo_result: None,
            topo_preview_active: false,
            topo_dirty_gpu: false,
            gpu_bench_requested: false,
            gpu_bench_dims: [48, 48, 24],
            gpu_bench_iters: 120,
            gpu_bench_result: None,
        }
    }
}

impl CommercialCaeState {
    fn battery_span(&self) -> Option<(f64, f64)> {
        let r = self.battery_result.as_ref()?;
        let t0 = *r.times_s.first()?;
        let t1 = *r.times_s.last()?;
        (t0.is_finite() && t1.is_finite() && t1 > t0).then_some((t0, t1))
    }

    /// Advances EV runaway playback (whole run in `TRANSIENT_PLAYBACK_BASE_S / speed` seconds).
    /// Returns `true` while animating.
    pub fn tick_battery_playback(&mut self, visible: bool, speed: f32, looping: bool) -> bool {
        if !self.battery_playing || !visible {
            self.battery_last_tick = None;
            return false;
        }
        let Some((t0, t1)) = self.battery_span() else {
            self.battery_playing = false;
            return false;
        };
        let now = std::time::Instant::now();
        let dt = self
            .battery_last_tick
            .map(|p| now.duration_since(p).as_secs_f64().min(0.1))
            .unwrap_or(0.0);
        self.battery_last_tick = Some(now);
        let dur = t1 - t0;
        let rate = dur / crate::ui::TRANSIENT_PLAYBACK_BASE_S * speed.clamp(0.01, 4.0) as f64;
        let mut t = self.battery_play_t.unwrap_or(t0).clamp(t0, t1) + dt * rate;
        if t >= t1 {
            if looping {
                t = t0 + (t - t1).rem_euclid(dur);
            } else {
                t = t1;
                self.battery_playing = false;
            }
        }
        self.battery_play_t = Some(t);
        true
    }

    pub fn toggle_battery_play(&mut self) {
        let Some((t0, t1)) = self.battery_span() else {
            return;
        };
        self.battery_playing = !self.battery_playing;
        if self.battery_playing && self.battery_play_t.is_none_or(|t| t >= t1 - 1e-9) {
            self.battery_play_t = Some(t0);
        }
    }

    /// Steps 1/60 of the EV runaway timeline forward / backward (pauses playback).
    pub fn step_battery_playback(&mut self, dir: i32) {
        let Some((t0, t1)) = self.battery_span() else {
            return;
        };
        self.battery_playing = false;
        let step = (t1 - t0) / 60.0;
        let t = self.battery_play_t.unwrap_or(t1) + dir.signum() as f64 * step;
        self.battery_play_t = Some(t.clamp(t0, t1));
    }
}

fn card_frame() -> egui::Frame {
    theme::card_frame()
}

/// Renders the dedicated Enterprise Commercial CAE Studio workspace tab.
pub fn draw_commercial_cae_tab(ui: &mut Ui, state: &mut AppState) {
    let lang = state.lang;

    // Top Sub-tab Ribbon
    egui::Frame::NONE
        .fill(theme::BG_SURFACE)
        .stroke(Stroke::new(1.0, theme::BORDER))
        .inner_margin(egui::Margin::symmetric(12, 8))
        .show(ui, |ui| {
            ui.set_min_width(ui.available_width());
            ui.horizontal_wrapped(|ui| {
                ui.label(
                    RichText::new(lang.pick(
                        "상용 CAE 멀티피직스 · 최적화 스튜디오",
                        "Commercial CAE Multiphysics & Optimization Studio",
                    ))
                    .strong()
                    .size(14.5)
                    .color(Color32::from_rgb(248, 250, 252)),
                );
                ui.separator();
                for (st, lbl_ko, lbl_en) in [
                    (
                        CommercialSubTab::Multiphysics,
                        "1. 3D NS CFD · 복사 · 배터리/PCB",
                        "1. 3D NS CFD · Radiosity · Battery/PCB",
                    ),
                    (
                        CommercialSubTab::OptimizeAndTopo,
                        "2. 파레토 최적화 · UQ · SIMP 위상최적화",
                        "2. Pareto Opt · Monte Carlo UQ · SIMP Topology",
                    ),
                    (
                        CommercialSubTab::InteropAndGpu,
                        "3. VTK/FMI/PDF · FLIR · GPU Compute",
                        "3. VTK/FMI/PDF · FLIR · GPU Compute",
                    ),
                ] {
                    let active = state.cae.sub_tab == st;
                    if theme::tab_button(ui, active, lang.pick(lbl_ko, lbl_en)).clicked() {
                        state.cae.sub_tab = st;
                    }
                }
            });
        });

    ScrollArea::vertical()
        .auto_shrink([false; 2])
        .show(ui, |ui| {
            ui.add_space(8.0);
            egui::Frame::NONE
                .inner_margin(egui::Margin::symmetric(14, 4))
                .show(ui, |ui| match state.cae.sub_tab {
                    CommercialSubTab::Multiphysics => draw_multiphysics_subtab(ui, state, lang),
                    CommercialSubTab::OptimizeAndTopo => draw_optimize_subtab(ui, state, lang),
                    CommercialSubTab::InteropAndGpu => draw_interop_subtab(ui, state, lang),
                });
            ui.add_space(16.0);
        });
}

// ===========================================================================
// Sub-tab 1: 3D Navier-Stokes CFD, S2S Radiation, Battery Runaway, PCB/Joule
// ===========================================================================

fn draw_multiphysics_subtab(ui: &mut Ui, state: &mut AppState, lang: Lang) {
    // Two cards side by side on wide screens; a single stacked column on narrow / mobile widths
    let n_cols = if ui.available_width() < 860.0 { 1 } else { 2 };
    ui.columns(n_cols, |cols| {
        let last = cols.len() - 1;
        // Left column: 3D Navier-Stokes + Boussinesq + S2S Radiosity
        card_frame().show(&mut cols[0], |ui| {
            ui.label(
                RichText::new(lang.pick(
                    "진성 3D Navier-Stokes CFD & 자연대류 부력(Boussinesq)",
                    "True 3D Navier-Stokes CFD & Boussinesq Natural Convection",
                ))
                .strong()
                .size(13.5)
                .color(Color32::from_rgb(96, 224, 245)),
            );
            ui.label(
                RichText::new(lang.pick(
                    "운동량·압력 포아송(div u = 0)·부력·에너지 방정식을 3D 격자에서 직접 해석해 와류·핀 우회·상승 열플룸을 3D 뷰포트 유선관으로 표시합니다.",
                    "Solves 3D momentum, Pressure Poisson (div u = 0), Boussinesq buoyancy & fluid energy, projecting live 3D streamlines into the viewport.",
                ))
                .size(11.0)
                .color(Color32::from_rgb(156, 172, 196)),
            );
            ui.add_space(6.0);
            ui.horizontal_wrapped(|ui| {
                ui.label(lang.pick("입구 풍속 [m/s]:", "Inlet Vel [m/s]:"));
                ui.add(
                    egui::DragValue::new(&mut state.cae.cfd3d_cfg.inlet_velocity_m_s)
                        .range(0.0..=15.0)
                        .speed(0.1)
                        .suffix(" m/s"),
                );
                ui.checkbox(
                    &mut state.cae.cfd3d_cfg.enable_buoyancy,
                    lang.pick("Boussinesq 부력", "Buoyancy"),
                );
                if ui
                    .small_button(lang.pick("자연대류 (0 m/s)", "Natural (0 m/s)"))
                    .clicked()
                {
                    state.cae.cfd3d_cfg.inlet_velocity_m_s = 0.0;
                    state.cae.cfd3d_cfg.enable_buoyancy = true;
                }
            });
            ui.horizontal_wrapped(|ui| {
                ui.label(lang.pick("축:", "Axis:"));
                for (ax, lbl) in [
                    (CfdFlowAxis::PosX, "+X"),
                    (CfdFlowAxis::NegX, "-X"),
                    (CfdFlowAxis::PosY, "+Y"),
                    (CfdFlowAxis::NegY, "-Y"),
                ] {
                    ui.selectable_value(&mut state.cae.cfd3d_cfg.axis, ax, lbl);
                }
                ui.label(lang.pick("스텝:", "Steps:"));
                ui.add(
                    egui::DragValue::new(&mut state.cae.cfd3d_cfg.n_steps)
                        .range(10..=50)
                        .speed(1),
                );
            });
            ui.add_space(4.0);
            ui.horizontal(|ui| {
                if ui
                    .add(
                        egui::Button::new(
                            RichText::new(lang.pick("▶ 3D Navier-Stokes 해석", "▶ Solve 3D Navier-Stokes"))
                                .color(Color32::WHITE),
                        )
                        .fill(Color32::from_rgb(14, 116, 144)),
                    )
                    .clicked()
                {
                    if let Some(ref sol) = state.solution_3d {
                        match solve_cfd_3d_navier_stokes(sol, &state.cae.cfd3d_cfg) {
                            Ok(res) => {
                                state.cae.cfd3d_result = Some(res);
                                state.cae.cfd3d_dirty_gpu = true;
                                state.show_cfd_arrows = true;
                                state.status_toast = lang
                                    .pick(
                                        "3D Navier-Stokes 유동 해석 완료 — 3D 뷰포트에서 유선·부력 플룸을 확인하세요!",
                                        "3D Navier-Stokes CFD complete — inspect streamlines & plume in 3D tab!",
                                    )
                                    .into();
                            }
                            Err(e) => state.status_toast = e,
                        }
                    }
                }
                if state.cae.cfd3d_result.is_some()
                    && ui
                        .button(lang.pick("3D 뷰포트에서 보기", "View in 3D"))
                        .clicked()
                {
                    state.cae.cfd3d_dirty_gpu = true;
                    state.show_cfd_arrows = true;
                    state.tab = WorkspaceTab::Thermal3D;
                }
            });
            if let Some(ref c3) = state.cae.cfd3d_result {
                ui.add_space(6.0);
                ui.label(
                    RichText::new(format!(
                        "격자 {}×{}×{} | 최대속도 {:.2} m/s | 부력 상승 Wz {:.2} m/s | ΔP {:.2} Pa | 최고 유체온도 {:.1}°C | 유선 {}가닥",
                        c3.dims[0],
                        c3.dims[1],
                        c3.dims[2],
                        c3.max_speed_m_s,
                        c3.max_buoyancy_w_m_s,
                        c3.pressure_drop_pa,
                        c3.t_outlet_max_c,
                        c3.streamlines.len()
                    ))
                    .size(11.5)
                    .color(theme::ACCENT_SOFT),
                );
            }
        });

        cols[0].add_space(10.0);

        // Surface-to-Surface View-Factor Radiation Card
        card_frame().show(&mut cols[0], |ui| {
            ui.label(
                RichText::new(lang.pick(
                    "표면 간 복사 형상계수(S2S View-Factor Radiosity)",
                    "Surface-to-Surface View-Factor Radiosity",
                ))
                .strong()
                .size(13.5)
                .color(theme::WARNING),
            );
            if ui
                .button(lang.pick("▶ 3D 씬 S2S 복사 열교환 해석", "▶ Solve S2S Enclosure Radiosity"))
                .clicked()
            {
                if let Some(ref sol) = state.solution_3d {
                    state.cae.s2s_result = Some(analyze_scene_s2s_radiation(&state.scene_3d, sol));
                }
            }
            if let Some(ref s2s) = state.cae.s2s_result {
                ui.add_space(4.0);
                ui.label(
                    RichText::new(format!(
                        "패치 {}면 | 부품 간 순 복사 교환: {:.2} W | 외기 복사 방열: {:.2} W",
                        s2s.patches.len(),
                        s2s.total_inter_surface_w,
                        s2s.total_ambient_rad_w
                    ))
                    .size(11.5)
                    .color(Color32::from_rgb(253, 224, 71)),
                );
                for ex in s2s.top_exchanges.iter().take(5) {
                    ui.label(
                        RichText::new(format!(
                            "  {} -> {}  |  F_ij={:.3}  |  Q={:.2} W",
                            ex.from_surface, ex.to_surface, ex.view_factor_ij, ex.net_heat_w
                        ))
                        .size(10.8)
                        .color(Color32::from_rgb(203, 213, 225)),
                    );
                }
            }
        });

        cols[0].add_space(10.0);

        // PCB Thermal Via & Joule Heating + DELPHI CTM
        card_frame().show(&mut cols[0], |ui| {
            ui.label(
                RichText::new(lang.pick(
                    "PCB 동박·열비아 이방성 계산기 & 버스바 줄 발열(I²R(T))",
                    "PCB Thermal Via Orthotropic Calculator & Busbar Joule Heating",
                ))
                .strong()
                .size(13.5)
                .color(Color32::from_rgb(167, 139, 250)),
            );
            let mut pcb_chg = false;
            ui.horizontal_wrapped(|ui| {
                ui.label(lang.pick("층수:", "Layers:"));
                pcb_chg |= ui
                    .add(egui::DragValue::new(&mut state.cae.pcb_spec.copper_layers).range(1..=16))
                    .changed();
                ui.label("Cu oz:");
                pcb_chg |= ui
                    .add(egui::DragValue::new(&mut state.cae.pcb_spec.copper_oz).range(0.5..=4.0).speed(0.25))
                    .changed();
                ui.label(lang.pick("비아 피치[mm]:", "Via Pitch[mm]:"));
                pcb_chg |= ui
                    .add(egui::DragValue::new(&mut state.cae.pcb_spec.via_pitch_mm).range(0.4..=4.0).speed(0.05))
                    .changed();
            });
            if pcb_chg {
                state.cae.pcb_result = Some(compute_pcb_effective_k(&state.cae.pcb_spec));
            }
            if let Some(ref pr) = state.cae.pcb_result {
                ui.label(
                    RichText::new(format!(
                        "PCB k_xy = {:.1} W/mK | k_z(비아 없음) = {:.2} -> k_z(비아 포함) = {:.2} W/mK ({:.1}× 향상)",
                        pr.k_xy_w_m_k,
                        pr.k_z_fr4_only_w_m_k,
                        pr.k_z_with_vias_w_m_k,
                        pr.k_z_enhancement_ratio
                    ))
                    .size(11.2)
                    .color(Color32::from_rgb(216, 180, 254)),
                );
            }
            ui.separator();
            let mut j_chg = false;
            ui.horizontal_wrapped(|ui| {
                ui.label(lang.pick("전류 [A]:", "Current [A]:"));
                j_chg |= ui
                    .add(egui::DragValue::new(&mut state.cae.joule_spec.current_a).range(5.0..=1500.0).speed(5.0))
                    .changed();
                ui.label(lang.pick("단면적 [mm²]:", "Area [mm²]:"));
                j_chg |= ui
                    .add(egui::DragValue::new(&mut state.cae.joule_spec.cross_section_mm2).range(0.5..=200.0).speed(0.5))
                    .changed();
            });
            if j_chg {
                state.cae.joule_result = Some(solve_joule_heating(&state.cae.joule_spec));
            }
            if let Some(ref jr) = state.cae.joule_result {
                ui.label(
                    RichText::new(format!(
                        "전류밀도 {:.1} A/mm² | 열간저항 {:.3} mΩ | 줄발열 {:.2} W | 정상온도 {:.1}°C {}",
                        jr.current_density_a_mm2,
                        jr.electrical_resistance_mohm,
                        jr.joule_power_w,
                        jr.steady_temp_c,
                        if jr.thermal_runaway_warning { "[과열 경고!]" } else { "[안전]" }
                    ))
                    .size(11.2)
                    .color(if jr.thermal_runaway_warning {
                        theme::DANGER
                    } else {
                        Color32::from_rgb(134, 239, 172)
                    }),
                );
            }
        });

        // Right column: EV/ESS Battery Thermal Runaway Arrhenius Propagation + DELPHI CTM
        card_frame().show(&mut cols[last], |ui| {
            ui.label(
                RichText::new(lang.pick(
                    "EV/ESS 리튬이온 배터리 열폭주 전파 (Arrhenius 반응역학)",
                    "EV/ESS Li-Ion Battery Thermal Runaway Propagation (Arrhenius)",
                ))
                .strong()
                .size(13.5)
                .color(theme::DANGER),
            );
            ui.horizontal_wrapped(|ui| {
                ui.label(lang.pick("셀 수:", "Cells:"));
                ui.add(egui::DragValue::new(&mut state.cae.battery_cfg.n_cells).range(3..=8));
                ui.label(lang.pick("단열패드 두께[mm]:", "Barrier [mm]:"));
                ui.add(
                    egui::DragValue::new(&mut state.cae.battery_cfg.barrier_thickness_mm)
                        .range(0.3..=8.0)
                        .speed(0.1),
                );
                ui.label(lang.pick("패드 k[W/mK]:", "Pad k:"));
                ui.add(
                    egui::DragValue::new(&mut state.cae.battery_cfg.barrier_k_w_m_k)
                        .range(0.015..=1.5)
                        .speed(0.005)
                        .fixed_decimals(3),
                );
            });
            ui.horizontal(|ui| {
                if ui
                    .add(
                        egui::Button::new(
                            RichText::new(lang.pick("▶ 열폭주 전파 해석", "▶ Run Runaway Sim"))
                                .color(Color32::WHITE),
                        )
                        .fill(Color32::from_rgb(185, 28, 28)),
                    )
                    .clicked()
                {
                    state.cae.battery_result =
                        Some(simulate_battery_thermal_runaway(&state.cae.battery_cfg));
                }
                if ui
                    .small_button(lang.pick("에어로젤 3mm (차단)", "Aerogel 3mm"))
                    .clicked()
                {
                    state.cae.battery_cfg.barrier_thickness_mm = 3.0;
                    state.cae.battery_cfg.barrier_k_w_m_k = 0.022;
                    state.cae.battery_result =
                        Some(simulate_battery_thermal_runaway(&state.cae.battery_cfg));
                }
                if ui
                    .small_button(lang.pick("실리콘 1mm (전파위험)", "Silicone 1mm"))
                    .clicked()
                {
                    state.cae.battery_cfg.barrier_thickness_mm = 1.0;
                    state.cae.battery_cfg.barrier_k_w_m_k = 0.45;
                    state.cae.battery_result =
                        Some(simulate_battery_thermal_runaway(&state.cae.battery_cfg));
                }
            });
            if let Some(ref br) = state.cae.battery_result {
                ui.add_space(6.0);
                ui.label(
                    RichText::new(lang.pick(&br.summary_ko, &br.summary_en))
                        .size(11.3)
                        .color(if br.propagation_arrested {
                            theme::SUCCESS
                        } else {
                            Color32::from_rgb(252, 165, 165)
                        }),
                );
                ui.add_space(4.0);
                draw_battery_runaway_chart(ui, br, state.cae.battery_play_t);
            }
            if state.cae.battery_result.is_some() {
                ui.add_space(4.0);
                draw_battery_playback(ui, state, lang);
            }
        });

        cols[last].add_space(10.0);

        // JEDEC JESD15-14 2-Resistor & DELPHI CTM Card
        card_frame().show(&mut cols[last], |ui| {
            ui.label(
                RichText::new(lang.pick(
                    "JEDEC JESD15-14 2-저항 & DELPHI 콤팩트 열모델(CTM)",
                    "JEDEC JESD15-14 2-Resistor & DELPHI Compact Thermal Model",
                ))
                .strong()
                .size(13.5)
                .color(theme::ACCENT_BRIGHT),
            );
            if ui
                .button(lang.pick("▶ 현재 3D 모델에서 DELPHI CTM 추출", "▶ Extract DELPHI CTM"))
                .clicked()
            {
                if let Some(ref sol) = state.solution_3d {
                    state.cae.delphi_ctm = Some(extract_delphi_ctm(&state.scene_3d, sol));
                }
            }
            if let Some(ref dm) = state.cae.delphi_ctm {
                ui.add_space(4.0);
                ui.label(
                    RichText::new(format!(
                        "R_jc(top) = {:.3} K/W | R_jb(board) = {:.3} K/W | R_j_side = {:.3} K/W\nR_top_io = {:.3} K/W | R_bot_io = {:.3} K/W | T_j = {:.1}°C, T_case = {:.1}°C, T_board = {:.1}°C",
                        dm.r_jc_top_k_w,
                        dm.r_jb_board_k_w,
                        dm.r_j_side_k_w,
                        dm.r_top_inner_outer_k_w,
                        dm.r_bot_inner_outer_k_w,
                        dm.t_junction_c,
                        dm.t_case_top_c,
                        dm.t_board_c
                    ))
                    .size(11.3)
                    .color(theme::ACCENT_SOFT),
                );
            }
        });
    });
}

// ===========================================================================
// Sub-tab 2: NSGA-II Pareto Optimization, Monte Carlo UQ & SIMP Topology Opt
// ===========================================================================

fn draw_optimize_subtab(ui: &mut Ui, state: &mut AppState, lang: Lang) {
    // Two cards side by side on wide screens; a single stacked column on narrow / mobile widths
    let n_cols = if ui.available_width() < 860.0 { 1 } else { 2 };
    ui.columns(n_cols, |cols| {
        let last = cols.len() - 1;
        // Left: NSGA-II Multi-Objective Pareto + SIMP Topology Optimization
        card_frame().show(&mut cols[0], |ui| {
            ui.label(
                RichText::new(lang.pick(
                    "다목적 NSGA-II 파레토 최적화 (질량·압력강하·최고온도 동시 최적화)",
                    "NSGA-II Multi-Objective Pareto Optimizer (Mass · ΔP · Tmax)",
                ))
                .strong()
                .size(13.5)
                .color(Color32::from_rgb(52, 211, 153)),
            );
            ui.horizontal_wrapped(|ui| {
                ui.label(lang.pick("발열 [W]:", "Heat [W]:"));
                ui.add(egui::DragValue::new(&mut state.cae.pareto_cfg.heat_load_w).range(10.0..=500.0));
                ui.label(lang.pick("목표 Tmax [°C]:", "Limit [°C]:"));
                ui.add(egui::DragValue::new(&mut state.cae.pareto_cfg.max_temp_limit_c).range(40.0..=150.0));
                if ui
                    .add(
                        egui::Button::new(
                            RichText::new(lang.pick("▶ 파레토 탐색", "▶ Run NSGA-II"))
                                .color(Color32::WHITE),
                        )
                        .fill(Color32::from_rgb(16, 128, 86)),
                    )
                    .clicked()
                {
                    state.cae.pareto_result = Some(run_pareto_optimization(&state.cae.pareto_cfg));
                }
            });
            if let Some(ref pr) = state.cae.pareto_result.clone() {
                let k = &pr.knee_design;
                ui.add_space(4.0);
                ui.label(
                    RichText::new(format!(
                        "평가 {}건 · 파레토 최적 {}건 | 추천 균형해(★): 핀 {}개 · 높이 {:.1}mm · 두께 {:.2}mm · {:.1}m/s -> Tmax {:.1}°C · 질량 {:.0}g · ΔP {:.1}Pa",
                        pr.evaluated_count,
                        pr.pareto_front.len(),
                        k.fin_count,
                        k.fin_height_mm,
                        k.fin_thickness_mm,
                        k.air_velocity_m_s,
                        k.t_max_c,
                        k.mass_g,
                        k.pressure_drop_pa
                    ))
                    .size(11.2)
                    .color(Color32::from_rgb(167, 243, 208)),
                );
                if ui
                    .small_button(lang.pick("★ 균형 최적안을 방열판 파라미터에 적용", "★ Apply Knee Design"))
                    .clicked()
                {
                    state.heatsink_params = pareto_to_heatsink_params(&state.cae.pareto_cfg, k);
                    state.status_toast = lang
                        .pick(
                            "파레토 최적 방열판 설계안을 적용했습니다!",
                            "Applied Pareto knee design to heatsink parameters!",
                        )
                        .into();
                }
                ui.add_space(4.0);
                draw_pareto_scatter(ui, pr);
            }
        });

        cols[0].add_space(10.0);

        // 3D SIMP Thermal Topology Optimization Card
        card_frame().show(&mut cols[0], |ui| {
            ui.label(
                RichText::new(lang.pick(
                    "3D 열 위상 최적화 (SIMP p=3 → 유기적 전열 형상 생성 · Kreate 전송)",
                    "3D SIMP Thermal Topology Optimization (Organic Heat Spreader → Kreate)",
                ))
                .strong()
                .size(13.5)
                .color(Color32::from_rgb(251, 146, 60)),
            );
            ui.horizontal_wrapped(|ui| {
                ui.label(lang.pick("체적 제약:", "Vol Frac:"));
                let mut vf_pct = (state.cae.topo_cfg.volume_fraction * 100.0).round();
                if ui
                    .add(egui::DragValue::new(&mut vf_pct).range(18.0..=65.0).suffix("%"))
                    .changed()
                {
                    state.cae.topo_cfg.volume_fraction = vf_pct / 100.0;
                }
                ui.label(lang.pick("반복:", "Iters:"));
                ui.add(egui::DragValue::new(&mut state.cae.topo_cfg.iterations).range(8..=24));
                if ui
                    .add(
                        egui::Button::new(
                            RichText::new(lang.pick("▶ SIMP 위상최적화 실행", "▶ Run 3D SIMP"))
                                .color(Color32::WHITE),
                        )
                        .fill(Color32::from_rgb(217, 119, 6)),
                    )
                    .clicked()
                {
                    match run_thermal_topology_opt(&state.cae.topo_cfg) {
                        Ok(res) => {
                            state.cae.topo_result = Some(res);
                            state.status_toast = lang
                                .pick(
                                    "3D SIMP 위상최적화 완료 — 3D 뷰포트에서 유기적 전열 형상을 확인하거나 Kreate로 전송하세요!",
                                    "3D SIMP Topology Optimization finished — view in 3D or push to Kreate!",
                                )
                                .into();
                        }
                        Err(e) => state.status_toast = e,
                    }
                }
            });
            if let Some(ref tr) = state.cae.topo_result {
                ui.add_space(4.0);
                ui.label(
                    RichText::new(format!(
                        "열 컴플라이언스 {:.1}% 저감 ({:.1} -> {:.1}) | 달성 체적률 {:.1}% | 최고온도 {:.1}°C | 추출 삼각형 {}개",
                        tr.compliance_reduction_pct,
                        tr.initial_compliance,
                        tr.final_compliance,
                        tr.achieved_volume_fraction * 100.0,
                        tr.t_max_c,
                        tr.extracted_mesh.indices.len()
                    ))
                    .size(11.2)
                    .color(Color32::from_rgb(254, 215, 170)),
                );
                ui.horizontal(|ui| {
                    if ui
                        .button(lang.pick("3D 뷰포트에서 유기 형상 보기", "Preview Organic Mesh in 3D"))
                        .clicked()
                    {
                        state.cae.topo_preview_active = true;
                        state.cae.topo_dirty_gpu = true;
                        state.tab = WorkspaceTab::Thermal3D;
                    }
                    if ui
                        .button(lang.pick("STL 파일로 저장", "Export STL"))
                        .clicked()
                    {
                        let out_p = std::env::temp_dir().join("kthermo_topology_opt.stl");
                        match write_ascii_stl(&tr.extracted_mesh, &out_p) {
                            Ok(()) => {
                                state.status_toast =
                                    format!("위상최적화 3D STL 저장 완료: {}", out_p.display());
                            }
                            Err(e) => state.status_toast = e,
                        }
                    }
                });
                ui.add_space(4.0);
                draw_compliance_curve(ui, &tr.compliance_history);
            }
        });

        // Right: Monte Carlo Uncertainty Quantification (UQ) & Tornado Sensitivity
        card_frame().show(&mut cols[last], |ui| {
            ui.label(
                RichText::new(lang.pick(
                    "몬테카를로 공차 해석(UQ 3σ/Cpk) & 토네이도 민감도 차트",
                    "Monte Carlo Uncertainty Quantification (3σ/Cpk) & Tornado Sensitivity",
                ))
                .strong()
                .size(13.5)
                .color(Color32::from_rgb(96, 165, 250)),
            );
            ui.horizontal_wrapped(|ui| {
                ui.label(lang.pick("샘플 수:", "Samples:"));
                ui.add(egui::DragValue::new(&mut state.cae.uq_cfg.n_samples).range(100..=3000).speed(50));
                ui.label(lang.pick("허용상한 [°C]:", "Spec Max [°C]:"));
                ui.add(egui::DragValue::new(&mut state.cae.uq_cfg.target_max_temp_c).range(40.0..=150.0));
                if ui
                    .add(
                        egui::Button::new(
                            RichText::new(lang.pick("▶ UQ 공차 해석", "▶ Run Monte Carlo UQ"))
                                .color(Color32::WHITE),
                        )
                        .fill(Color32::from_rgb(37, 99, 235)),
                    )
                    .clicked()
                {
                    if let Some(ref sol) = state.solution_3d {
                        state.cae.uq_cfg.nominal_power_w = sol.total_heat_in_w.max(5.0);
                        state.cae.uq_cfg.nominal_r_theta_k_w = sol.r_theta_ja_k_w.unwrap_or(0.58).max(0.08);
                        state.cae.uq_cfg.nominal_t_amb_c = state.scene_3d.t_ambient_k - 273.15;
                    }
                    state.cae.uq_result = Some(run_monte_carlo_uq(&state.cae.uq_cfg));
                }
            });
            if let Some(ref uq) = state.cae.uq_result {
                ui.add_space(6.0);
                ui.label(
                    RichText::new(format!(
                        "평균 {:.1}°C ± {:.2}°C | 95% 분위 {:.1}°C | 3σ 상한 {:.1}°C | 합격 확률 {:.1}% | Cpk = {:.2}",
                        uq.mean_temp_c,
                        uq.std_dev_c,
                        uq.p95_temp_c,
                        uq.p99_7_three_sigma_c,
                        uq.pass_probability_pct,
                        uq.cpk_index
                    ))
                    .size(11.5)
                    .color(if uq.pass_probability_pct >= 99.0 {
                        theme::SUCCESS
                    } else if uq.pass_probability_pct >= 90.0 {
                        Color32::from_rgb(250, 204, 21)
                    } else {
                        theme::DANGER
                    }),
                );
                ui.add_space(6.0);
                ui.label(
                    RichText::new(lang.pick("온도 분포 히스토그램", "Temperature Distribution Histogram"))
                        .size(11.0)
                        .color(theme::TEXT_MUTED),
                );
                draw_uq_histogram(ui, uq, state.cae.uq_cfg.target_max_temp_c);
                ui.add_space(8.0);
                ui.label(
                    RichText::new(lang.pick("토네이도 민감도 순위 (±2σ 영향도)", "Tornado Sensitivity Ranking (±2σ Swing)"))
                        .size(11.0)
                        .color(theme::TEXT_MUTED),
                );
                draw_tornado_chart(ui, uq, lang);
            }
        });
    });
}

// ===========================================================================
// Sub-tab 3: Enterprise Exports (VTK / FMI / PDF), FLIR Overlay, 2D Cut-Plane & GPU Compute
// ===========================================================================

fn draw_interop_subtab(ui: &mut Ui, state: &mut AppState, lang: Lang) {
    // Two cards side by side on wide screens; a single stacked column on narrow / mobile widths
    let n_cols = if ui.available_width() < 860.0 { 1 } else { 2 };
    ui.columns(n_cols, |cols| {
        let last = cols.len() - 1;
        // Left: Standard CAE Exports + Stretched Grid Audit + WGSL GPU Compute
        card_frame().show(&mut cols[0], |ui| {
            ui.label(
                RichText::new(lang.pick(
                    "상용 CAE 표준 내보내기 (ParaView VTK · FMI 2.0 FMU · 결재 PDF)",
                    "Enterprise CAE Exporters (ParaView VTK · FMI 2.0 FMU · Approval PDF)",
                ))
                .strong()
                .size(13.5)
                .color(theme::ACCENT_BRIGHT),
            );
            ui.horizontal_wrapped(|ui| {
                ui.label(lang.pick("문서번호:", "Doc ID:"));
                ui.add(egui::TextEdit::singleline(&mut state.cae.pdf_doc_id).desired_width(105.0));
                ui.label(lang.pick("작성자:", "Engineer:"));
                ui.add(egui::TextEdit::singleline(&mut state.cae.pdf_engineer).desired_width(110.0));
            });
            ui.add_space(4.0);
            ui.horizontal_wrapped(|ui| {
                if ui
                    .button(lang.pick("ParaView .vtk 3D 볼륨 저장", "Export ParaView .vtk"))
                    .clicked()
                {
                    if let Some(ref sol) = state.solution_3d {
                        let p = std::env::temp_dir().join("kthermo_volume_field.vtk");
                        match export_vtk_volume(sol, &p) {
                            Ok(()) => {
                                state.status_toast = format!("ParaView VTK 저장 완료: {}", p.display());
                            }
                            Err(e) => state.status_toast = e,
                        }
                    }
                }
                if ui
                    .button(lang.pick("FMI 2.0 FMU (Simulink/Modelica)", "Export FMI 2.0 FMU"))
                    .clicked()
                {
                    if let Some(ref sol) = state.solution_3d {
                        if let Ok(rc) = extract_rc_thermal_network(&state.scene_3d, Some(sol), 3) {
                            let dir = std::env::temp_dir().join("kthermo_fmi2_fmu");
                            match export_fmi2_model(&state.scene_3d.title, &rc, &dir) {
                                Ok((xml, c)) => {
                                    state.status_toast = format!("FMI 2.0 FMU 생성 완료: {xml} & {c}");
                                }
                                Err(e) => state.status_toast = e,
                            }
                        }
                    }
                }
                if ui
                    .add(
                        egui::Button::new(
                            RichText::new(lang.pick("결재용 PDF 보고서 생성", "Export Approval PDF"))
                                .color(Color32::WHITE),
                        )
                        .fill(Color32::from_rgb(37, 99, 235)),
                    )
                    .clicked()
                {
                    if let Some(ref sol) = state.solution_3d {
                        let p = std::env::temp_dir().join("kthermo_approval_report.pdf");
                        match export_pdf_report(
                            &state.scene_3d,
                            sol,
                            &state.cae.pdf_doc_id,
                            &state.cae.pdf_engineer,
                            &p,
                        ) {
                            Ok(()) => {
                                state.status_toast = format!("결재용 PDF 저장 완료: {}", p.display());
                            }
                            Err(e) => state.status_toast = e,
                        }
                    }
                }
            });
        });

        cols[0].add_space(10.0);

        // Stretched Grid & WGSL GPU Compute Benchmark Card
        card_frame().show(&mut cols[0], |ui| {
            ui.label(
                RichText::new(lang.pick(
                    "WGSL GPU Compute 솔버 가속 & 비균일 경계 스냅 격자 진단",
                    "WGSL GPU Compute Acceleration & Boundary-Snapped Stretched Grid Audit",
                ))
                .strong()
                .size(13.5)
                .color(Color32::from_rgb(167, 139, 250)),
            );
            ui.horizontal_wrapped(|ui| {
                ui.label(lang.pick("GPU 격자:", "GPU Grid:"));
                ui.add(egui::DragValue::new(&mut state.cae.gpu_bench_dims[0]).range(16..=96));
                ui.label("×");
                ui.add(egui::DragValue::new(&mut state.cae.gpu_bench_dims[1]).range(16..=96));
                ui.label("×");
                ui.add(egui::DragValue::new(&mut state.cae.gpu_bench_dims[2]).range(8..=64));
                if ui
                    .add(
                        egui::Button::new(
                            RichText::new(lang.pick("▶ WGSL GPU Compute 실행", "▶ Run GPU Compute"))
                                .color(Color32::WHITE),
                        )
                        .fill(Color32::from_rgb(109, 40, 217)),
                    )
                    .clicked()
                {
                    state.cae.gpu_bench_requested = true;
                }
            });
            if let Some(ref gb) = state.cae.gpu_bench_result {
                ui.add_space(4.0);
                ui.label(
                    RichText::new(format!(
                        "GPU: {} | {}셀 × {}회 = {:.1} ms ({:.1} Mcells/s) | Tmax {:.1}°C",
                        gb.adapter_info,
                        gb.total_cells,
                        gb.iterations,
                        gb.elapsed_ms,
                        gb.throughput_mcells_per_s,
                        gb.t_max_c
                    ))
                    .size(11.3)
                    .color(Color32::from_rgb(216, 180, 254)),
                );
            }
            ui.separator();
            if ui
                .button(lang.pick("▶ 비균일 경계 스냅 격자 품질 계산", "▶ Audit Stretched Cartesian Grid"))
                .clicked()
            {
                let (dmin, dmax) = state.scene_3d.bounds();
                let aabbs: Vec<([f32; 3], [f32; 3])> =
                    state.scene_3d.bodies.iter().map(|b| b.mesh.bounds()).collect();
                let g = StretchedGrid3D::from_body_bounds(dmin, dmax, &aabbs, [36, 36, 28]);
                state.cae.stretched_grid_info =
                    Some((g.x.len(), g.y.len(), g.z.len(), g.max_stretch_ratio()));
            }
            if let Some((nx, ny, nz, ratio)) = state.cae.stretched_grid_info {
                ui.label(
                    RichText::new(format!(
                        "경계 스냅 격자: {nx}×{ny}×{nz} ({}셀) | 최대 인접 신장률: {ratio:.2}× (SSOR-PCG 활성)",
                        nx * ny * nz
                    ))
                    .size(11.2)
                    .color(Color32::from_rgb(134, 239, 172)),
                );
            }
        });

        // Right: FLIR Radiometric CSV Overlay Comparison + 2D Cut-Plane Heatmap
        card_frame().show(&mut cols[last], |ui| {
            ui.label(
                RichText::new(lang.pick(
                    "FLIR 열화상 실측 CSV 비교 오차맵(ΔT / RMSE) & 2D 단면 컨투어",
                    "FLIR Thermal Camera CSV Error Map (ΔT / RMSE) & 2D Cut-Plane Contour",
                ))
                .strong()
                .size(13.5)
                .color(theme::WARNING),
            );
            ui.horizontal_wrapped(|ui| {
                ui.label(lang.pick("단면 축:", "Slice Axis:"));
                for (ax, lbl) in [(0, "X"), (1, "Y"), (2, "Z")] {
                    ui.selectable_value(&mut state.cae.cut_plane_axis, ax, lbl);
                }
                ui.add(egui::Slider::new(&mut state.cae.cut_plane_frac, 0.05..=0.95).show_value(false));
                if ui
                    .button(lang.pick("2D 단면 갱신", "Extract 2D Slice"))
                    .clicked()
                {
                    if let Some(ref sol) = state.solution_3d {
                        state.cae.cut_plane_2d = Some(extract_cut_plane_2d(
                            sol,
                            state.cae.cut_plane_axis,
                            state.cae.cut_plane_frac,
                        ));
                    }
                }
                if ui
                    .button(lang.pick("FLIR 실측 데모 비교", "Run FLIR CSV Compare"))
                    .clicked()
                {
                    if let Some(ref sol) = state.solution_3d {
                        let csv = generate_demo_flir_csv(
                            sol,
                            state.cae.cut_plane_axis,
                            state.cae.cut_plane_frac,
                        );
                        if let Ok(cmp) = compare_flir_csv(
                            sol,
                            &csv,
                            state.cae.cut_plane_axis,
                            state.cae.cut_plane_frac,
                        ) {
                            state.cae.flir_result = Some(cmp);
                        }
                        state.cae.cut_plane_2d = Some(extract_cut_plane_2d(
                            sol,
                            state.cae.cut_plane_axis,
                            state.cae.cut_plane_frac,
                        ));
                    }
                }
            });
            if let Some(ref fl) = state.cae.flir_result {
                ui.add_space(4.0);
                ui.label(
                    RichText::new(format!(
                        "FLIR 실측 대비 RMSE = {:.2}°C | MAE = {:.2}°C | 최대 오차 {:.2}°C | 실측 Tmax {:.1}°C vs 해석 {:.1}°C",
                        fl.rmse_c,
                        fl.mae_c,
                        fl.max_abs_err_c,
                        fl.measured_max_c,
                        fl.simulated_max_c
                    ))
                    .size(11.3)
                    .color(Color32::from_rgb(253, 224, 71)),
                );
            }
            if let Some(ref sl) = state.cae.cut_plane_2d {
                ui.add_space(6.0);
                draw_cut_plane_heatmap(ui, sl, state.colormap);
            }
        });
    });
}

// ===========================================================================
// Reusable Interactive Vector Charts (Battery Runaway, Pareto, UQ, Tornado, Cut-Plane)
// ===========================================================================

fn draw_battery_runaway_chart(ui: &mut Ui, res: &BatteryRunawayResult, cursor_t: Option<f64>) {
    let (rect, _) = ui.allocate_exact_size(
        Vec2::new(ui.available_width().max(260.0), 185.0),
        egui::Sense::hover(),
    );
    let p = ui.painter_at(rect);
    p.rect_filled(rect, 6.0, Color32::from_rgb(10, 14, 22));
    p.rect_stroke(
        rect,
        6.0,
        Stroke::new(1.0, Color32::from_rgb(38, 48, 68)),
        egui::StrokeKind::Inside,
    );

    let pad_l = 42.0;
    let pad_r = 12.0;
    let pad_t = 14.0;
    let pad_b = 22.0;
    let plot = Rect::from_min_max(
        Pos2::new(rect.left() + pad_l, rect.top() + pad_t),
        Pos2::new(rect.right() - pad_r, rect.bottom() - pad_b),
    );
    let t_max = res.times_s.last().copied().unwrap_or(1.0).max(1.0);
    let y_max = res.peak_temp_c.max(250.0);

    // 180°C runaway onset threshold line
    let y_180 = plot.bottom() - (180.0 / y_max) as f32 * plot.height();
    p.line_segment(
        [
            Pos2::new(plot.left(), y_180),
            Pos2::new(plot.right(), y_180),
        ],
        Stroke::new(1.0, Color32::from_rgba_unmultiplied(248, 113, 113, 140)),
    );
    p.text(
        Pos2::new(plot.right() - 4.0, y_180 - 3.0),
        egui::Align2::RIGHT_BOTTOM,
        "Runaway Onset 180°C",
        egui::FontId::proportional(9.5),
        theme::DANGER,
    );

    let palette = [
        Color32::from_rgb(239, 68, 68),
        Color32::from_rgb(251, 146, 60),
        Color32::from_rgb(250, 204, 21),
        Color32::from_rgb(52, 211, 153),
        theme::ACCENT_BRIGHT,
        Color32::from_rgb(167, 139, 250),
    ];
    for (ci, series) in res.cell_temps_c.iter().enumerate() {
        let col = palette[ci % palette.len()];
        let pts: Vec<Pos2> = res
            .times_s
            .iter()
            .zip(series)
            .map(|(&t, &tc)| {
                let x = plot.left() + (t / t_max) as f32 * plot.width();
                let y = plot.bottom() - (tc.clamp(0.0, y_max) / y_max) as f32 * plot.height();
                Pos2::new(x, y)
            })
            .collect();
        if pts.len() >= 2 {
            p.add(egui::Shape::line(pts, Stroke::new(1.8, col)));
        }
    }
    p.text(
        Pos2::new(plot.left() - 4.0, plot.top()),
        egui::Align2::RIGHT_TOP,
        format!("{y_max:.0}°C"),
        egui::FontId::proportional(9.5),
        theme::TEXT_MUTED,
    );
    p.text(
        Pos2::new(plot.right(), plot.bottom() + 4.0),
        egui::Align2::RIGHT_TOP,
        format!("{t_max:.0} s"),
        egui::FontId::proportional(9.5),
        theme::TEXT_MUTED,
    );
    // Playback cursor synced with the runaway timeline
    if let Some(ct) = cursor_t.filter(|t| t.is_finite()) {
        let x = plot.left() + (ct / t_max).clamp(0.0, 1.0) as f32 * plot.width();
        p.line_segment(
            [Pos2::new(x, plot.top()), Pos2::new(x, plot.bottom())],
            Stroke::new(1.4, Color32::from_rgba_unmultiplied(255, 236, 160, 210)),
        );
        for (ci, series) in res.cell_temps_c.iter().enumerate() {
            if let Some(tc) = interp_series(&res.times_s, series, ct) {
                let y = plot.bottom() - (tc.clamp(0.0, y_max) / y_max) as f32 * plot.height();
                p.circle_filled(Pos2::new(x, y), 3.2, palette[ci % palette.len()]);
            }
        }
    }
}

/// Linear interpolation of `values(times)` at `t` (clamped to the series range).
fn interp_series(times: &[f64], values: &[f64], t: f64) -> Option<f64> {
    let n = times.len().min(values.len());
    if n == 0 {
        return None;
    }
    if n == 1 {
        return values.first().copied();
    }
    let hi = times[..n].partition_point(|&x| x <= t).clamp(1, n - 1);
    let (ta, tb) = (times[hi - 1], times[hi]);
    let w = ((t - ta) / (tb - ta).max(1e-12)).clamp(0.0, 1.0);
    Some(values[hi - 1] + (values[hi] - values[hi - 1]) * w)
}

/// EV runaway playback: transport controls, shared speed presets, timeline scrubber and a
/// cell-by-cell pack strip colored by the interpolated temperature at the playback time.
fn draw_battery_playback(ui: &mut Ui, state: &mut AppState, lang: Lang) {
    let Some((t0, t1)) = state
        .cae
        .battery_result
        .as_ref()
        .and_then(|r| Some((*r.times_s.first()?, *r.times_s.last()?)))
        .filter(|(a, b)| b > a)
    else {
        return;
    };
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing.x = 4.0;
        if ui.small_button("⏮").clicked() {
            state.cae.battery_playing = false;
            state.cae.battery_play_t = Some(t0);
        }
        if ui
            .small_button("⏪")
            .on_hover_text(lang.pick("뒤로 ( , )", "Step back ( , )"))
            .clicked()
        {
            state.cae.step_battery_playback(-1);
        }
        let playing = state.cae.battery_playing;
        let lbl = if playing {
            lang.pick("⏸ 일시정지", "⏸ Pause")
        } else {
            lang.pick("▶ 전파 재생", "▶ Play propagation")
        };
        if ui
            .add(egui::Button::new(RichText::new(lbl).strong()).selected(playing))
            .on_hover_text(lang.pick("재생 / 일시정지 (Space)", "Play / pause (Space)"))
            .clicked()
        {
            state.cae.toggle_battery_play();
        }
        if ui
            .small_button("⏩")
            .on_hover_text(lang.pick("앞으로 ( . )", "Step forward ( . )"))
            .clicked()
        {
            state.cae.step_battery_playback(1);
        }
        ui.add(egui::Button::new(RichText::new("🔁").size(12.0)).selected(state.playback_loop))
            .on_hover_text(lang.pick("반복 재생 (L)", "Loop playback (L)"))
            .clicked()
            .then(|| state.playback_loop = !state.playback_loop);
        ui.separator();
        crate::ui::draw_speed_controls(ui, state, lang, true);
    });
    let mut t = state.cae.battery_play_t.unwrap_or(t1).clamp(t0, t1);
    ui.horizontal(|ui| {
        ui.spacing_mut().slider_width = (ui.available_width() * 0.6).clamp(110.0, 420.0);
        if ui
            .add(egui::Slider::new(&mut t, t0..=t1).show_value(false))
            .changed()
        {
            state.cae.battery_playing = false;
            state.cae.battery_play_t = Some(t);
        }
        ui.label(
            RichText::new(format!("t = {t:.0} / {t1:.0} s"))
                .monospace()
                .size(11.0),
        );
    });

    // Cell pack strip at the playback time
    let Some(res) = state.cae.battery_result.as_ref() else {
        return;
    };
    let n = res.cell_temps_c.len().max(1);
    let (rect, _) = ui.allocate_exact_size(
        Vec2::new(ui.available_width().max(200.0), 46.0),
        egui::Sense::hover(),
    );
    let p = ui.painter_at(rect);
    let gap = 4.0;
    let cw = ((rect.width() - gap * (n as f32 - 1.0)) / n as f32).max(8.0);
    let t_lo = res
        .cell_temps_c
        .iter()
        .filter_map(|s| s.first().copied())
        .fold(f64::INFINITY, f64::min)
        .min(25.0);
    let t_hi = res.peak_temp_c.max(250.0);
    for (ci, series) in res.cell_temps_c.iter().enumerate() {
        let tc = interp_series(&res.times_s, series, t).unwrap_or(t_lo);
        let f = ((tc - t_lo) / (t_hi - t_lo).max(1.0)).clamp(0.0, 1.0) as f32;
        let c = ColormapKind::Inferno.sample(0.10 + 0.88 * f);
        let fill = Color32::from_rgb(
            (c[0] * 255.0) as u8,
            (c[1] * 255.0) as u8,
            (c[2] * 255.0) as u8,
        );
        let x = rect.left() + ci as f32 * (cw + gap);
        let cell = Rect::from_min_size(Pos2::new(x, rect.top()), Vec2::new(cw, rect.height()));
        p.rect_filled(cell, 4.0, fill);
        let runaway = tc >= 180.0;
        p.rect_stroke(
            cell,
            4.0,
            Stroke::new(
                if runaway { 2.0 } else { 1.0 },
                if runaway {
                    theme::DANGER
                } else {
                    Color32::from_rgb(60, 72, 96)
                },
            ),
            egui::StrokeKind::Inside,
        );
        let txt_col = if f > 0.55 {
            Color32::from_rgb(20, 16, 12)
        } else {
            Color32::WHITE
        };
        p.text(
            Pos2::new(cell.center().x, cell.top() + 4.0),
            egui::Align2::CENTER_TOP,
            format!("C{}", ci + 1),
            egui::FontId::proportional(10.0),
            txt_col,
        );
        p.text(
            Pos2::new(cell.center().x, cell.bottom() - 4.0),
            egui::Align2::CENTER_BOTTOM,
            format!("{tc:.0}°C"),
            egui::FontId::monospace(10.0),
            txt_col,
        );
    }
}

fn draw_pareto_scatter(ui: &mut Ui, res: &ParetoOptResult) {
    let (rect, _) = ui.allocate_exact_size(
        Vec2::new(ui.available_width().max(260.0), 175.0),
        egui::Sense::hover(),
    );
    let p = ui.painter_at(rect);
    p.rect_filled(rect, 6.0, Color32::from_rgb(10, 14, 22));
    p.rect_stroke(
        rect,
        6.0,
        Stroke::new(1.0, Color32::from_rgb(38, 48, 68)),
        egui::StrokeKind::Inside,
    );

    let plot = Rect::from_min_max(
        Pos2::new(rect.left() + 44.0, rect.top() + 14.0),
        Pos2::new(rect.right() - 14.0, rect.bottom() - 22.0),
    );
    let m_lo = res
        .all_evaluated
        .iter()
        .map(|d| d.mass_g)
        .fold(f64::INFINITY, f64::min);
    let m_hi = res
        .all_evaluated
        .iter()
        .map(|d| d.mass_g)
        .fold(f64::NEG_INFINITY, f64::max)
        .max(m_lo + 1.0);
    let t_lo = res
        .all_evaluated
        .iter()
        .map(|d| d.t_max_c)
        .fold(f64::INFINITY, f64::min);
    let t_hi = res
        .all_evaluated
        .iter()
        .map(|d| d.t_max_c)
        .fold(f64::NEG_INFINITY, f64::max)
        .max(t_lo + 1.0);

    let to_pos = |m: f64, t: f64| {
        Pos2::new(
            plot.left() + ((m - m_lo) / (m_hi - m_lo)) as f32 * plot.width(),
            plot.bottom() - ((t - t_lo) / (t_hi - t_lo)) as f32 * plot.height(),
        )
    };

    for d in &res.all_evaluated {
        let col = if d.is_pareto_front {
            Color32::from_rgb(52, 211, 153)
        } else {
            Color32::from_rgba_unmultiplied(100, 116, 139, 130)
        };
        p.circle_filled(
            to_pos(d.mass_g, d.t_max_c),
            if d.is_pareto_front { 4.2 } else { 2.6 },
            col,
        );
    }
    let mut sorted_front: Vec<_> = res.pareto_front.iter().collect();
    sorted_front.sort_by(|a, b| a.mass_g.total_cmp(&b.mass_g));
    let mut env_pts: Vec<Pos2> = Vec::new();
    let mut best_t = f64::INFINITY;
    for d in sorted_front {
        if d.t_max_c < best_t - 0.05 {
            best_t = d.t_max_c;
            env_pts.push(to_pos(d.mass_g, d.t_max_c));
        }
    }
    if env_pts.len() >= 2 {
        p.add(egui::Shape::line(
            env_pts,
            Stroke::new(1.8, Color32::from_rgb(52, 211, 153)),
        ));
    }
    let kp = to_pos(res.knee_design.mass_g, res.knee_design.t_max_c);
    p.circle_filled(kp, 6.2, Color32::from_rgb(250, 204, 21));
    p.text(
        Pos2::new(plot.left() - 4.0, plot.top()),
        egui::Align2::RIGHT_TOP,
        format!("{t_hi:.0}°C"),
        egui::FontId::proportional(9.5),
        theme::TEXT_MUTED,
    );
    p.text(
        Pos2::new(plot.right(), plot.bottom() + 4.0),
        egui::Align2::RIGHT_TOP,
        format!("Mass {m_hi:.0} g"),
        egui::FontId::proportional(9.5),
        theme::TEXT_MUTED,
    );
}

fn draw_compliance_curve(ui: &mut Ui, hist: &[f64]) {
    if hist.len() < 2 {
        return;
    }
    let (rect, _) = ui.allocate_exact_size(
        Vec2::new(ui.available_width().max(260.0), 110.0),
        egui::Sense::hover(),
    );
    let p = ui.painter_at(rect);
    p.rect_filled(rect, 6.0, Color32::from_rgb(10, 14, 22));
    let plot = Rect::from_min_max(
        Pos2::new(rect.left() + 44.0, rect.top() + 10.0),
        Pos2::new(rect.right() - 10.0, rect.bottom() - 18.0),
    );
    let lo = hist.iter().copied().fold(f64::INFINITY, f64::min);
    let hi = hist
        .iter()
        .copied()
        .fold(f64::NEG_INFINITY, f64::max)
        .max(lo + 1e-6);
    let pts: Vec<Pos2> = hist
        .iter()
        .enumerate()
        .map(|(i, &v)| {
            let x = plot.left() + (i as f32 / (hist.len() - 1) as f32) * plot.width();
            let y = plot.bottom() - ((v - lo) / (hi - lo)) as f32 * plot.height();
            Pos2::new(x, y)
        })
        .collect();
    p.add(egui::Shape::line(
        pts,
        Stroke::new(2.0, Color32::from_rgb(251, 146, 60)),
    ));
    p.text(
        Pos2::new(plot.right(), plot.top()),
        egui::Align2::RIGHT_TOP,
        "SIMP Compliance J(rho)",
        egui::FontId::proportional(9.5),
        Color32::from_rgb(253, 186, 116),
    );
}

fn draw_uq_histogram(ui: &mut Ui, uq: &MonteCarloUqResult, limit_c: f64) {
    let (rect, _) = ui.allocate_exact_size(
        Vec2::new(ui.available_width().max(260.0), 130.0),
        egui::Sense::hover(),
    );
    let p = ui.painter_at(rect);
    p.rect_filled(rect, 6.0, Color32::from_rgb(10, 14, 22));
    let plot = Rect::from_min_max(
        Pos2::new(rect.left() + 14.0, rect.top() + 12.0),
        Pos2::new(rect.right() - 14.0, rect.bottom() - 20.0),
    );
    let n = uq.histogram_bins.len().max(1);
    let max_c = uq
        .histogram_bins
        .iter()
        .map(|b| b.1)
        .max()
        .unwrap_or(1)
        .max(1);
    let bw = plot.width() / n as f32;
    for (i, &(temp, cnt)) in uq.histogram_bins.iter().enumerate() {
        let h = (cnt as f32 / max_c as f32) * plot.height();
        let bar = Rect::from_min_max(
            Pos2::new(plot.left() + i as f32 * bw + 1.5, plot.bottom() - h),
            Pos2::new(plot.left() + (i + 1) as f32 * bw - 1.5, plot.bottom()),
        );
        let col = if temp <= limit_c {
            theme::ACCENT_BRIGHT
        } else {
            Color32::from_rgb(239, 68, 68)
        };
        p.rect_filled(bar, 2.0, col);
    }
    if let (Some(first), Some(last)) = (uq.histogram_bins.first(), uq.histogram_bins.last()) {
        p.text(
            Pos2::new(plot.left(), plot.bottom() + 4.0),
            egui::Align2::LEFT_TOP,
            format!("{:.1}°C", first.0),
            egui::FontId::proportional(9.5),
            theme::TEXT_MUTED,
        );
        p.text(
            Pos2::new(plot.right(), plot.bottom() + 4.0),
            egui::Align2::RIGHT_TOP,
            format!("{:.1}°C", last.0),
            egui::FontId::proportional(9.5),
            theme::TEXT_MUTED,
        );
    }
}

fn draw_tornado_chart(ui: &mut Ui, uq: &MonteCarloUqResult, lang: Lang) {
    let max_swing = uq
        .tornado_bars
        .iter()
        .map(|b| b.swing_c)
        .fold(0.1_f64, f64::max);
    for bar in &uq.tornado_bars {
        ui.horizontal(|ui| {
            ui.add_sized(
                [150.0, 18.0],
                egui::Label::new(
                    RichText::new(lang.pick(&bar.factor_ko, &bar.factor_en))
                        .size(10.8)
                        .color(Color32::from_rgb(203, 213, 225)),
                ),
            );
            let avail = (ui.available_width() - 62.0).max(80.0);
            let (rect, _) = ui.allocate_exact_size(Vec2::new(avail, 14.0), egui::Sense::hover());
            let p = ui.painter_at(rect);
            p.rect_filled(rect, 3.0, Color32::from_rgb(22, 30, 44));
            let frac = (bar.swing_c / max_swing).clamp(0.05, 1.0) as f32;
            let fill = Rect::from_min_size(rect.min, Vec2::new(rect.width() * frac, rect.height()));
            p.rect_filled(fill, 3.0, Color32::from_rgb(245, 158, 11));
            ui.label(
                RichText::new(format!("±{:.1}°C", bar.swing_c * 0.5))
                    .size(10.5)
                    .color(Color32::from_rgb(253, 224, 71)),
            );
        });
    }
}

fn draw_cut_plane_heatmap(ui: &mut Ui, slice: &CutPlaneSlice2D, cmap: ColormapKind) {
    let (rect, _) = ui.allocate_exact_size(
        Vec2::new(ui.available_width().max(240.0), 210.0),
        egui::Sense::hover(),
    );
    let p = ui.painter_at(rect);
    p.rect_filled(rect, 6.0, Color32::from_rgb(10, 14, 22));
    let plot = Rect::from_min_max(
        Pos2::new(rect.left() + 10.0, rect.top() + 18.0),
        Pos2::new(rect.right() - 10.0, rect.bottom() - 18.0),
    );
    let cw = plot.width() / slice.nu.max(1) as f32;
    let ch = plot.height() / slice.nv.max(1) as f32;
    let span = (slice.t_max_c - slice.t_min_c).max(0.5);
    for iv in 0..slice.nv {
        for iu in 0..slice.nu {
            let t = slice
                .temps_c
                .get(iu + iv * slice.nu)
                .copied()
                .unwrap_or(f32::NAN);
            if !t.is_finite() {
                continue;
            }
            let norm = ((t - slice.t_min_c) / span).clamp(0.0, 1.0);
            let rgb = cmap.sample(norm);
            let col = Color32::from_rgb(
                (rgb[0] * 255.0) as u8,
                (rgb[1] * 255.0) as u8,
                (rgb[2] * 255.0) as u8,
            );
            let cell = Rect::from_min_size(
                Pos2::new(
                    plot.left() + iu as f32 * cw,
                    plot.bottom() - (iv + 1) as f32 * ch,
                ),
                Vec2::new(cw + 0.5, ch + 0.5),
            );
            p.rect_filled(cell, 0.0, col);
        }
    }
    p.text(
        Pos2::new(plot.left(), rect.top() + 3.0),
        egui::Align2::LEFT_TOP,
        format!(
            "2D Slice ({} vs {}, coord={:.1} mm | {:.1}°C .. {:.1}°C)",
            slice.u_label, slice.v_label, slice.slice_coord_mm, slice.t_min_c, slice.t_max_c
        ),
        egui::FontId::proportional(10.2),
        Color32::from_rgb(203, 213, 225),
    );
}

fn write_ascii_stl(
    mesh: &kthermo_core::mesh3d::TriMesh,
    path: &std::path::Path,
) -> Result<(), String> {
    use std::fmt::Write;
    let mut s = String::with_capacity(mesh.indices.len() * 140);
    writeln!(&mut s, "solid kthermo_topology").ok();
    for &[i0, i1, i2] in &mesh.indices {
        let p0 = mesh.positions[i0 as usize];
        let p1 = mesh.positions[i1 as usize];
        let p2 = mesh.positions[i2 as usize];
        let n = mesh
            .normals
            .get(i0 as usize)
            .copied()
            .unwrap_or([0.0, 0.0, 1.0]);
        writeln!(&mut s, "  facet normal {:.6} {:.6} {:.6}", n[0], n[1], n[2]).ok();
        writeln!(&mut s, "    outer loop").ok();
        writeln!(
            &mut s,
            "      vertex {:.6} {:.6} {:.6}",
            p0[0], p0[1], p0[2]
        )
        .ok();
        writeln!(
            &mut s,
            "      vertex {:.6} {:.6} {:.6}",
            p1[0], p1[1], p1[2]
        )
        .ok();
        writeln!(
            &mut s,
            "      vertex {:.6} {:.6} {:.6}",
            p2[0], p2[1], p2[2]
        )
        .ok();
        writeln!(&mut s, "    endloop").ok();
        writeln!(&mut s, "  endfacet").ok();
    }
    writeln!(&mut s, "endsolid kthermo_topology").ok();
    std::fs::write(path, s).map_err(|e| format!("STL 저장 실패: {e}"))
}

/// Renders compact A/B Diff, 3D Isosurface, and 3D Direct Face-Click BC controls in the 3D viewport toolbar.
pub fn draw_3d_commercial_toolbar_extras(ui: &mut Ui, state: &mut AppState, lang: Lang) {
    ui.separator();
    // 1. A/B Baseline Save & ΔT Diff Mode
    if ui
        .small_button(lang.pick("기준안 A 저장", "Save Base A"))
        .on_hover_text(lang.pick(
            "현재 3D 해석 결과를 기준안(A)으로 저장하고 설계 변경 후 ΔT 차이맵 비교",
            "Save current 3D solution as Baseline A to compare ΔT after design changes",
        ))
        .clicked()
    {
        if let Some(ref sol) = state.solution_3d {
            state.cae.baseline_solution = Some(sol.clone());
            state.cae.baseline_label = format!("Base A ({:.1}°C)", sol.t_max_k - 273.15);
            state.cae.ab_diff = None;
            state.status_toast = lang
                .pick(
                    "기준안 A 저장 완료 — 조건을 바꾼 뒤 재해석하면 'ΔT 비교'로 냉각 개선량을 볼 수 있습니다.",
                    "Baseline A saved — re-solve after changes to inspect ΔT diff map!",
                )
                .into();
        }
    }
    if let (Some(ref base), Some(ref cur)) = (&state.cae.baseline_solution, &state.solution_3d) {
        let is_dt = state.field_mode == FieldMode3D::DeltaT;
        if ui
            .selectable_label(is_dt, lang.pick("ΔT 비교", "ΔT Diff"))
            .clicked()
        {
            state.cae.ab_diff = Some(compute_ab_diff(base, cur, &state.cae.baseline_label));
            state.field_mode = if is_dt {
                FieldMode3D::Temperature
            } else {
                FieldMode3D::DeltaT
            };
            state.mesh_dirty_gpu = true;
        }
    }

    // 2. 3D Isosurface Toggle + Threshold
    if ui
        .checkbox(
            &mut state.cae.show_isosurface,
            lang.pick("등온면", "IsoShell"),
        )
        .on_hover_text(lang.pick(
            "Marching Tetrahedra 3D 등온면 껍질 추출 (예: 허용온도 초과 위험 영역 시각화)",
            "Extract 3D Marching-Tetrahedra temperature isosurface shell",
        ))
        .changed()
    {
        if state.cae.show_isosurface {
            if let Some(ref sol) = state.solution_3d {
                let mid = 0.5 * ((sol.t_min_k + sol.t_max_k) as f32 - 546.30);
                if state.cae.iso_temp_c < (sol.t_min_k as f32 - 273.15)
                    || state.cae.iso_temp_c > (sol.t_max_k as f32 - 273.15)
                {
                    state.cae.iso_temp_c = mid;
                }
            }
        }
        state.cae.iso_dirty_gpu = true;
    }
    if state.cae.show_isosurface {
        let (lo, hi) = state
            .solution_3d
            .as_ref()
            .map(|s| {
                (
                    (s.t_min_k - 273.15) as f32 + 0.5,
                    (s.t_max_k - 273.15) as f32 - 0.5,
                )
            })
            .unwrap_or((25.0, 100.0));
        if ui
            .add(
                egui::DragValue::new(&mut state.cae.iso_temp_c)
                    .range(lo..=hi.max(lo + 1.0))
                    .speed(0.5)
                    .suffix("°C"),
            )
            .changed()
        {
            state.cae.iso_dirty_gpu = true;
        }
    }

    // 3. Direct 3D Face-Click BC Mode
    ui.checkbox(
        &mut state.cae.face_pick_mode,
        lang.pick("면 선택 BC", "Face BC"),
    )
    .on_hover_text(lang.pick(
        "활성화 후 3D 모델 면을 직접 클릭해 열유속·대류·고정온도 경계조건을 즉시 부여합니다",
        "Click any 3D body face directly in the viewport to assign heat flux, convection, or fixed temp BC",
    ));

    if state.cae.topo_preview_active
        && ui
            .small_button(lang.pick("원본 3D 복귀", "Exit Topo View"))
            .clicked()
    {
        state.cae.topo_preview_active = false;
        state.mesh_dirty_gpu = true;
    }
}

/// Floating/inline quick boundary-condition card shown when a user clicks a 3D face in `Face BC` mode.
pub fn draw_picked_face_bc_bar(ui: &mut Ui, state: &mut AppState, lang: Lang) {
    let Some(face) = state.cae.picked_face.clone() else {
        return;
    };
    egui::Frame::NONE
        .fill(Color32::from_rgb(24, 34, 52))
        .stroke(Stroke::new(1.0, theme::ACCENT_BRIGHT))
        .inner_margin(egui::Margin::symmetric(10, 4))
        .show(ui, |ui| {
            ui.horizontal_wrapped(|ui| {
                ui.label(
                    RichText::new(format!(
                        "{}: {} ({:?})",
                        lang.pick("선택된 3D 면", "Selected 3D Face"),
                        face.body_name,
                        face.face_side
                    ))
                    .strong()
                    .size(11.5)
                    .color(theme::INFO),
                );
                for (ki, lbl) in [
                    (0, lang.pick("열유속 [W/m²]", "Flux [W/m²]")),
                    (1, lang.pick("고정온도 [°C]", "Fixed T [°C]")),
                    (2, lang.pick("대류 h [W/m²K]", "Conv h")),
                    (3, lang.pick("단열", "Adiabatic")),
                ] {
                    ui.selectable_value(&mut state.cae.quick_bc_kind_idx, ki, lbl);
                }
                if state.cae.quick_bc_kind_idx < 3 {
                    ui.add(egui::DragValue::new(&mut state.cae.quick_bc_val).speed(10.0));
                }
                if ui
                    .add(
                        egui::Button::new(
                            RichText::new(lang.pick("적용 & 해석", "Apply & Solve"))
                                .color(Color32::WHITE),
                        )
                        .fill(Color32::from_rgb(37, 99, 235))
                        .small(),
                    )
                    .clicked()
                {
                    let kind = match state.cae.quick_bc_kind_idx {
                        0 => kthermo_core::mesh3d::FaceBoundaryKind::HeatFlux {
                            q_w_m2: state.cae.quick_bc_val,
                        },
                        1 => kthermo_core::mesh3d::FaceBoundaryKind::FixedTemp {
                            t_k: state.cae.quick_bc_val + 273.15,
                        },
                        2 => kthermo_core::mesh3d::FaceBoundaryKind::Convection {
                            h_w_m2_k: state.cae.quick_bc_val.max(0.5),
                            t_amb_k: state.scene_3d.t_ambient_k,
                        },
                        _ => kthermo_core::mesh3d::FaceBoundaryKind::Adiabatic,
                    };
                    state.push_undo_snapshot();
                    state.scene_3d.face_bcs.retain(|bc| {
                        !(bc.side == face.face_side
                            && bc.body_name.as_deref() == Some(face.body_name.as_str()))
                    });
                    state
                        .scene_3d
                        .face_bcs
                        .push(kthermo_core::mesh3d::FaceBoundaryPatch {
                            body_name: Some(face.body_name.clone()),
                            side: face.face_side,
                            kind,
                        });
                    state.cae.picked_face = None;
                    state.start_3d_solver_async();
                }
                if ui.small_button("×").clicked() {
                    state.cae.picked_face = None;
                }
            });
        });
}
