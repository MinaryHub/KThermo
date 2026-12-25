//! Enterprise Commercial CAE Studio UI Module (Phases 1–3):
//! - Sub-tab 1: True 3D Navier-Stokes + Boussinesq Natural Convection, S2S View-Factor Radiosity,
//!   PCB Thermal Via Calculator, Electro-Thermal Joule Heating, EV/ESS Battery Thermal Runaway, DELPHI CTM
//! - Sub-tab 2: NSGA-II Multi-Objective Pareto Frontier, Monte Carlo UQ + Tornado Sensitivity,
//!   3D SIMP Thermal Topology Optimization (with live 3D Preview & Kreate CAD export)
//! - Sub-tab 3: ParaView VTK, FMI 2.0 FMU, Native Approval PDF, FLIR CSV Overlay Error Map,
//!   2D Cut-Plane Contour Slice, Boundary-Snapped Stretched Grid Audit & WGSL GPU Compute Benchmark

use egui::{Color32, Pos2, Rect, RichText, ScrollArea, Stroke, Ui, Vec2};

use kthermo_core::cfd3d::{Cfd3DConfig, Cfd3DSolution};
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
use kthermo_core::mesh3d::{ThermalPreset3D, ThermalScene3D};
use kthermo_core::optimize_uq::{
    pareto_to_heatsink_params, run_monte_carlo_uq, run_pareto_optimization, MonteCarloUqConfig,
    MonteCarloUqResult, ParetoDesignPoint, ParetoOptConfig, ParetoOptResult,
};
use kthermo_core::post3d::{compute_ab_diff, extract_cut_plane_2d, AbDiffSummary, CutPlaneSlice2D};
use kthermo_core::radiation_s2s::{analyze_scene_s2s_radiation, S2SRadiationResult};
use kthermo_core::reliability::extract_rc_thermal_network;
use kthermo_core::solver3d::ThermalSolution3D;
use kthermo_core::solver_accel::StretchedGrid3D;
use kthermo_core::topology_opt::{run_thermal_topology_opt, TopologyOptConfig, TopologyOptResult};
use kthermo_core::ColormapKind;

use crate::gpu_solver::GpuComputeBenchmark;
use crate::i18n::{Lang, UxLevel, WorkspaceTab};
use crate::renderer3d::{FieldMode3D, PickedBodyFace};
use crate::smart_controls::{PresetChip, SmartParam, SmartUsizeParam, UnitDomain};
use crate::ui::{AppState, StudyKind};
use crate::ui_guided::{draw_help_button, HelpTopic};
#[cfg(not(target_os = "android"))]
use kthermo_core::updater::open_path_in_os;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CommercialSubTab {
    Multiphysics,
    OptimizeAndTopo,
    InteropAndGpu,
}

/// Consolidated state for all Commercial-Grade CAE tools (Phases 1–3).
pub struct CommercialCaeState {
    pub sub_tab: CommercialSubTab,
    pub show_expert_in_beginner: bool,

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
    /// Measured file the comparison belongs to; `None` for the built-in synthetic demo.
    pub flir_file: Option<String>,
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
    pub delphi_ctm: Option<DelphiCompactModel>,

    // Phase 3: Pareto, Monte Carlo UQ, SIMP Topology Opt, WGSL GPU Compute
    pub pareto_cfg: ParetoOptConfig,
    pub pareto_result: Option<ParetoOptResult>,
    /// Settings `pareto_result` was computed with; the sliders may have moved since.
    pub pareto_run_cfg: ParetoOptConfig,
    pub uq_cfg: MonteCarloUqConfig,
    pub uq_result: Option<MonteCarloUqResult>,
    /// Temperature limit `uq_result` was judged against.
    pub uq_limit_c: f64,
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
            show_expert_in_beginner: false,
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
            flir_file: None,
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
            delphi_ctm: None,
            pareto_cfg: ParetoOptConfig::default(),
            pareto_result: None,
            pareto_run_cfg: ParetoOptConfig::default(),
            uq_cfg: MonteCarloUqConfig::default(),
            uq_result: None,
            uq_limit_c: MonteCarloUqConfig::default().target_max_temp_c,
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

/// Runs the tolerance study around the solved model.
///
/// The study scales one junction-to-ambient resistance, so it only applies to models whose peak
/// temperature really follows from heat load × resistance.
fn uq_for_solution(
    base: &MonteCarloUqConfig,
    sol: &ThermalSolution3D,
    t_ambient_k: f64,
) -> Option<(MonteCarloUqConfig, MonteCarloUqResult)> {
    let r = sol.r_theta_ja_k_w.filter(|r| r.is_finite() && *r > 0.0)?;
    let typical = MonteCarloUqConfig::default();
    let cfg = MonteCarloUqConfig {
        nominal_power_w: sol.total_heat_in_w,
        nominal_r_theta_k_w: r,
        // The interface keeps its typical share of the total; a fixed value could exceed it.
        nominal_r_tim_k_w: r * typical.nominal_r_tim_k_w / typical.nominal_r_theta_k_w,
        nominal_t_amb_c: t_ambient_k - 273.15,
        ..base.clone()
    };
    let res = run_monte_carlo_uq(&cfg);
    ((res.nominal_temp_c - (sol.t_max_k - 273.15)).abs() < 1.0).then_some((cfg, res))
}

fn run_uq(state: &mut AppState) {
    let Some(sol) = state.current_solution() else {
        return;
    };
    match uq_for_solution(&state.cae.uq_cfg, &sol, state.scene_3d.t_ambient_k) {
        Some((cfg, res)) => {
            state.cae.uq_limit_c = cfg.target_max_temp_c;
            state.cae.uq_cfg = cfg;
            state.cae.uq_result = Some(res);
        }
        None => {
            state.cae.uq_result = None;
            state.status_toast = state
                .lang
                .pick(
                    "이 모델은 단일 열저항(Rθ_ja)으로 표현되지 않아 공차 해석을 적용할 수 없습니다",
                    "Cannot run the tolerance study: this model has no single Rθ_ja",
                )
                .into();
        }
    }
}

/// Searches with the current settings. Returns the balanced design.
fn run_pareto(state: &mut AppState) -> ParetoDesignPoint {
    let res = run_pareto_optimization(&state.cae.pareto_cfg);
    let knee = res.knee_design.clone();
    state.cae.pareto_run_cfg = state.cae.pareto_cfg.clone();
    state.cae.pareto_result = Some(res);
    knee
}

/// Replaces the model with a Pareto design (one undo step) and starts the 3D solve.
pub fn apply_pareto_design(state: &mut AppState, design: &ParetoDesignPoint) {
    if state.cae.baseline_solution.is_none() {
        if let Some(ref sol) = state.solution_3d {
            state.cae.baseline_solution = Some(sol.clone());
            state.cae.baseline_label = format!("Base A ({:.1}°C)", sol.t_max_k - 273.15);
        }
    }
    let hp = pareto_to_heatsink_params(&state.cae.pareto_run_cfg, design);
    let mut scene = ThermalScene3D::from_heatsink(&hp);
    scene.cfd.enabled = true;
    scene.cfd.inlet_velocity_m_s = design.air_velocity_m_s;
    // The history entry must hold the old parameters, so they change after it is taken.
    state.replace_scene(scene, Some(ThermalPreset3D::CpuFinnedHeatsink));
    state.heatsink_params = hp;
    state.start_3d_solver_async();
}

/// Default value and drag speed for the quick face condition of each kind.
const QUICK_BC: [(f64, f64); 3] = [(15_000.0, 100.0), (60.0, 0.5), (25.0, 0.5)];

fn card_frame() -> egui::Frame {
    egui::Frame::NONE
        .fill(Color32::from_rgb(17, 23, 35))
        .stroke(Stroke::new(1.0, Color32::from_rgb(38, 50, 72)))
        .corner_radius(egui::CornerRadius::same(8))
        .inner_margin(egui::Margin::same(12))
}

fn draw_two_col_responsive(
    ui: &mut Ui,
    state: &mut AppState,
    lang: Lang,
    left: fn(&mut Ui, &mut AppState, Lang),
    right: fn(&mut Ui, &mut AppState, Lang),
) {
    if ui.available_width() < 760.0 {
        left(ui, state, lang);
        ui.add_space(10.0);
        right(ui, state, lang);
    } else {
        ui.columns(2, |cols| {
            left(&mut cols[0], state, lang);
            right(&mut cols[1], state, lang);
        });
    }
}

/// Renders the dedicated Enterprise Commercial CAE Studio workspace tab.
pub fn draw_commercial_cae_tab(ui: &mut Ui, state: &mut AppState) {
    let lang = state.lang;
    let is_narrow = ui.available_width() < 760.0;

    // Top Sub-tab Ribbon
    egui::Frame::NONE
        .fill(Color32::from_rgb(14, 19, 30))
        .inner_margin(egui::Margin::symmetric(if is_narrow { 8 } else { 12 }, 8))
        .show(ui, |ui| {
            ui.horizontal_wrapped(|ui| {
                ui.label(
                    RichText::new(if is_narrow {
                        lang.pick("상용 CAE 스튜디오", "Enterprise CAE")
                    } else {
                        lang.pick(
                            "상용 CAE 멀티피직스 · 최적화 스튜디오",
                            "Commercial CAE Multiphysics & Optimization Studio",
                        )
                    })
                    .strong()
                    .size(if is_narrow { 13.5 } else { 14.5 })
                    .color(Color32::from_rgb(248, 250, 252)),
                );
                if !is_narrow {
                    ui.separator();
                }
                for (st, lbl_ko, lbl_en, short_ko, short_en, beg_ko, beg_en) in [
                    (
                        CommercialSubTab::Multiphysics,
                        "1. 3D NS CFD · 복사 · 배터리/PCB",
                        "1. 3D NS CFD · Radiosity · Battery/PCB",
                        "1. CFD·복사",
                        "1. CFD·Rad",
                        "1. 바람·복사·배터리 안전",
                        "1. Airflow · Radiation · Battery",
                    ),
                    (
                        CommercialSubTab::OptimizeAndTopo,
                        "2. 파레토 최적화 · UQ · SIMP 위상최적화",
                        "2. Pareto Opt · Monte Carlo UQ · SIMP Topology",
                        "2. 파레토·UQ",
                        "2. Opt·UQ",
                        "2. 자동 최적 설계·불량률",
                        "2. Auto-Design · Yield",
                    ),
                    (
                        CommercialSubTab::InteropAndGpu,
                        "3. VTK/FMI/PDF · FLIR · GPU Compute",
                        "3. VTK/FMI/PDF · FLIR · GPU Compute",
                        "3. VTK·GPU",
                        "3. VTK·GPU",
                        "3. 보고서·실측 비교",
                        "3. Reports · Compare",
                    ),
                ] {
                    let active = state.cae.sub_tab == st;
                    let text = if is_narrow {
                        lang.pick(short_ko, short_en)
                    } else if state.ux_level == UxLevel::Beginner {
                        lang.pick(beg_ko, beg_en)
                    } else {
                        lang.pick(lbl_ko, lbl_en)
                    };
                    let btn = egui::Button::new(
                        RichText::new(text)
                            .size(if is_narrow { 11.5 } else { 12.0 })
                            .strong()
                            .color(if active {
                                Color32::WHITE
                            } else {
                                Color32::from_rgb(168, 184, 206)
                            }),
                    )
                    .fill(if active {
                        Color32::from_rgb(37, 99, 235)
                    } else {
                        Color32::from_rgb(24, 32, 48)
                    })
                    .min_size(Vec2::new(0.0, if is_narrow { 32.0 } else { 26.0 }));
                    if ui.add(btn).clicked() {
                        state.cae.sub_tab = st;
                    }
                }
            });
        });

    ScrollArea::vertical()
        .auto_shrink([false; 2])
        .show(ui, |ui| {
            ui.add_space(6.0);
            egui::Frame::NONE
                .inner_margin(egui::Margin::symmetric(if is_narrow { 8 } else { 14 }, 4))
                .show(ui, |ui| {
                    if state.ux_level == UxLevel::Beginner {
                        draw_beginner_commercial_wizard(ui, state, lang, is_narrow);
                        ui.add_space(8.0);
                        if state.cae.show_expert_in_beginner {
                            match state.cae.sub_tab {
                                CommercialSubTab::Multiphysics => {
                                    draw_multiphysics_subtab(ui, state, lang)
                                }
                                CommercialSubTab::OptimizeAndTopo => {
                                    draw_optimize_subtab(ui, state, lang)
                                }
                                CommercialSubTab::InteropAndGpu => {
                                    draw_interop_subtab(ui, state, lang)
                                }
                            }
                        } else {
                            draw_beginner_commercial_summary_cards(ui, state, lang);
                        }
                    } else {
                        match state.cae.sub_tab {
                            CommercialSubTab::Multiphysics => {
                                draw_multiphysics_subtab(ui, state, lang)
                            }
                            CommercialSubTab::OptimizeAndTopo => {
                                draw_optimize_subtab(ui, state, lang)
                            }
                            CommercialSubTab::InteropAndGpu => draw_interop_subtab(ui, state, lang),
                        }
                    }
                });
            ui.add_space(16.0);
        });
}

fn draw_beginner_commercial_summary_cards(ui: &mut Ui, state: &mut AppState, lang: Lang) {
    let has_any = state.cae.pareto_result.is_some()
        || state.cae.uq_result.is_some()
        || state.cae.topo_result.is_some()
        || state.cae.cfd3d_result.is_some();
    if !has_any {
        return;
    }

    if let Some(pr) = state.cae.pareto_result.clone() {
        let k = &pr.knee_design;
        card_frame().show(ui, |ui| {
            ui.horizontal_wrapped(|ui| {
                ui.label(
                    RichText::new(lang.pick(
                        "★ 자동 최적 방열판 추천 결과",
                        "★ Auto-Designed Heatsink Summary",
                    ))
                    .strong()
                    .size(13.0)
                    .color(Color32::from_rgb(52, 211, 153)),
                );
                if ui
                    .small_button(lang.pick("3D 모델에 적용 →", "Apply to 3D →"))
                    .clicked()
                {
                    apply_pareto_design(state, k);
                    state.tab = WorkspaceTab::Thermal3D;
                }
            });
            ui.label(
                RichText::new(if lang == Lang::Ko { format!(
                    "{} · {} {}개 · {:.1}mm · {:.1}m/s  →  Tmax {:.1}°C (1D 모델) · {:.0}g · ΔP {:.1}Pa",
                    lang.pick("추천 균형안", "Balanced Knee"),
                    lang.pick("핀", "Fins"),
                    k.fin_count,
                    k.fin_height_mm,
                    k.air_velocity_m_s,
                    k.t_max_c,
                    k.mass_g,
                    k.pressure_drop_pa
                ) } else { format!(
                    "{} · {} {} · {:.1}mm · {:.1}m/s  →  Tmax {:.1}°C (1D model) · {:.0}g · ΔP {:.1}Pa",
                    lang.pick("추천 균형안", "Balanced Knee"),
                    lang.pick("핀", "Fins"),
                    k.fin_count,
                    k.fin_height_mm,
                    k.air_velocity_m_s,
                    k.t_max_c,
                    k.mass_g,
                    k.pressure_drop_pa
                ) })
                .size(11.6)
                .color(Color32::from_rgb(226, 232, 240)),
            );
        });
        ui.add_space(6.0);
    }

    if let Some(uq) = state.cae.uq_result.clone() {
        let pass_n = (uq.pass_probability_pct * 10.0).round().clamp(0.0, 1000.0) as usize;
        let fail_pct = (100.0 - uq.pass_probability_pct).max(0.0);
        let accent = if uq.cpk_index >= 1.33 {
            Color32::from_rgb(52, 211, 153)
        } else if uq.cpk_index >= 1.0 {
            Color32::from_rgb(251, 191, 36)
        } else {
            Color32::from_rgb(248, 113, 113)
        };
        card_frame().show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.label(
                    RichText::new(lang.pick(
                        "● 양산 공차 합격률 요약",
                        "● Manufacturing Yield Summary",
                    ))
                    .strong()
                    .size(13.0)
                    .color(accent),
                );
                draw_help_button(
                    ui,
                    &mut state.active_help_topic,
                    HelpTopic::CpkYield,
                    lang,
                );
            });
            ui.label(
                RichText::new(if lang == Lang::Ko {
                    format!(
                        "1,000개 양산 시 약 {pass_n}개 안전 합격 (불량률 {fail_pct:.2}% · Cpk = {:.2})",
                        uq.cpk_index
                    )
                } else {
                    format!(
                        "~{pass_n} / 1,000 units pass safely ({fail_pct:.2}% risk · Cpk = {:.2})",
                        uq.cpk_index
                    )
                })
                .size(12.2)
                .strong()
                .color(Color32::from_rgb(241, 245, 249)),
            );
            // Compact histogram bar strip
            if !uq.histogram_bins.is_empty() {
                let max_cnt = uq
                    .histogram_bins
                    .iter()
                    .map(|(_, c)| *c)
                    .max()
                    .unwrap_or(1)
                    .max(1) as f32;
                let w = ui.available_width().clamp(160.0, 520.0);
                let (rect, _) = ui.allocate_exact_size(Vec2::new(w, 46.0), egui::Sense::hover());
                ui.painter()
                    .rect_filled(rect, 5.0, Color32::from_rgb(12, 18, 28));
                let n = uq.histogram_bins.len() as f32;
                let bw = (rect.width() - 8.0) / n.max(1.0);
                let lim_c = state.cae.uq_limit_c;
                for (i, (temp_c, cnt)) in uq.histogram_bins.iter().enumerate() {
                    let frac = (*cnt as f32 / max_cnt).clamp(0.04, 1.0);
                    let bh = frac * (rect.height() - 10.0);
                    let x0 = rect.left() + 4.0 + i as f32 * bw;
                    let r = Rect::from_min_max(
                        Pos2::new(x0 + 1.0, rect.bottom() - 4.0 - bh),
                        Pos2::new((x0 + bw - 1.0).max(x0 + 2.0), rect.bottom() - 4.0),
                    );
                    let col = if *temp_c <= lim_c {
                        Color32::from_rgb(52, 211, 153)
                    } else {
                        Color32::from_rgb(248, 113, 113)
                    };
                    ui.painter().rect_filled(r, 2.0, col);
                }
            }
        });
        ui.add_space(6.0);
    }

    if let Some(ref topo) = state.cae.topo_result {
        card_frame().show(ui, |ui| {
            ui.horizontal_wrapped(|ui| {
                ui.label(
                    RichText::new(lang.pick(
                        "★ 3D 형상 위상최적화 결과",
                        "★ 3D Topology Optimization Result",
                    ))
                    .strong()
                    .size(13.0)
                    .color(Color32::from_rgb(167, 139, 250)),
                );
                if ui
                    .small_button(lang.pick("3D 뷰포트에서 보기 →", "Preview in 3D →"))
                    .clicked()
                {
                    state.cae.topo_preview_active = true;
                    state.cae.topo_dirty_gpu = true;
                    state.tab = WorkspaceTab::Thermal3D;
                }
            });
            ui.label(
                RichText::new(format!(
                    "{}: {:.1}%  ·  {}: {:.0}%  ·  Tmax {:.1}°C",
                    lang.pick(
                        "초기 균일안 대비 컴플라이언스 저감",
                        "Compliance reduction vs uniform start"
                    ),
                    topo.compliance_reduction_pct,
                    lang.pick("재료 사용 비율", "Volume Fraction"),
                    topo.achieved_volume_fraction * 100.0,
                    topo.solid_t_max_c
                ))
                .size(11.6)
                .color(Color32::from_rgb(226, 232, 240)),
            );
        });
        ui.add_space(6.0);
    }

    if let Some(ref cfd) = state.cae.cfd3d_result {
        card_frame().show(ui, |ui| {
            ui.horizontal_wrapped(|ui| {
                ui.label(
                    RichText::new(lang.pick(
                        "🌀 3D 공기 유동 시뮬레이션 완료",
                        "🌀 3D Airflow CFD Complete",
                    ))
                    .strong()
                    .size(13.0)
                    .color(Color32::from_rgb(56, 189, 248)),
                );
                if ui
                    .small_button(lang.pick("3D 뷰포트에서 유선 보기 →", "View Streamlines →"))
                    .clicked()
                {
                    state.show_cfd_arrows = true;
                    state.cae.cfd3d_dirty_gpu = true;
                    state.tab = WorkspaceTab::Thermal3D;
                }
            });
            ui.label(
                RichText::new(format!(
                    "{} {:.2} m/s  ·  {} {:.1} Pa  ·  {} {:.1}°C",
                    lang.pick("최대 풍속", "Max speed"),
                    cfd.max_speed_m_s,
                    lang.pick("압력강하", "dP"),
                    cfd.pressure_drop_pa,
                    lang.pick("출구 최고온도", "Hottest outlet air"),
                    cfd.t_outlet_max_c
                ))
                .size(11.6)
                .color(Color32::from_rgb(226, 232, 240)),
            );
            draw_cfd_state(ui, cfd, lang);
        });
    }
}

/// Whether the airflow result is a steady state or the time average of an unsteady flow.
pub fn cfd_state_text(cfd: &Cfd3DSolution, lang: Lang) -> String {
    let steady = if cfd.converged {
        lang.pick("● 정상상태 도달", "● Steady state reached")
    } else {
        lang.pick(
            "⚠ 정상상태 미도달 — 비정상 유동의 시간 평균값",
            "⚠ Not steady — time average of an unsteady flow",
        )
    };
    format!(
        "{steady} ({} {:.2} s)",
        lang.pick("모사 시간", "simulated"),
        cfd.simulated_time_s
    )
}

fn draw_cfd_state(ui: &mut Ui, cfd: &Cfd3DSolution, lang: Lang) {
    let color = if cfd.converged {
        Color32::from_rgb(134, 239, 172)
    } else {
        Color32::from_rgb(251, 191, 36)
    };
    ui.label(
        RichText::new(cfd_state_text(cfd, lang))
            .size(11.5)
            .color(color),
    );
}

fn draw_beginner_commercial_wizard(ui: &mut Ui, state: &mut AppState, lang: Lang, is_narrow: bool) {
    egui::Frame::NONE
        .fill(Color32::from_rgb(16, 26, 42))
        .stroke(Stroke::new(1.2, Color32::from_rgb(56, 189, 248)))
        .corner_radius(egui::CornerRadius::same(10))
        .inner_margin(egui::Margin::same(12))
        .show(ui, |ui| {
            let wiz_title = RichText::new(lang.pick(
                "🌱 초보자 원클릭 상용 CAE 마법사 (동일 전문가 엔진 100% 구동)",
                "🌱 Guided 1-Click Commercial CAE Wizard (100% Full Expert Engines)",
            ))
            .strong()
            .size(13.8)
            .color(Color32::from_rgb(125, 211, 252));
            let exp_lbl = if state.cae.show_expert_in_beginner {
                lang.pick("세부 설정 접기 ▲", "Hide Details ▲")
            } else {
                lang.pick("전문가 세부 패널 보기 ▼", "Show Detailed Panels ▼")
            };
            if is_narrow {
                ui.label(wiz_title);
                ui.horizontal_wrapped(|ui| {
                    if ui.small_button(exp_lbl).clicked() {
                        state.cae.show_expert_in_beginner = !state.cae.show_expert_in_beginner;
                    }
                    if ui
                        .small_button(lang.pick("🔬 전문가 모드로 전환", "🔬 Switch to Expert"))
                        .clicked()
                    {
                        state.ux_level = UxLevel::Expert;
                    }
                });
            } else {
                ui.horizontal(|ui| {
                    ui.label(wiz_title);
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if ui
                            .small_button(lang.pick("🔬 전문가 모드로 전환", "🔬 Switch to Expert"))
                            .clicked()
                        {
                            state.ux_level = UxLevel::Expert;
                        }
                        if ui.small_button(exp_lbl).clicked() {
                            state.cae.show_expert_in_beginner = !state.cae.show_expert_in_beginner;
                        }
                    });
                });
            }
            ui.label(
                RichText::new(lang.pick(
                    "복잡한 알고리즘 설정 없이 목표만 누르면 NSGA-II 다목적 최적화 · 몬테카를로 3σ 공차 검증 · 3D SIMP 위상최적화를 즉시 실행합니다.",
                    "Run NSGA-II Pareto design, Monte Carlo 3σ yield verification, and 3D SIMP organic topology optimization in one click.",
                ))
                .size(11.2)
                .color(Color32::from_rgb(176, 194, 218)),
            );
            ui.add_space(6.0);

            SmartParam::new(
                "wiz_target_t",
                lang.pick("목표 허용 최고온도", "Target Max Temp"),
                &mut state.cae.pareto_cfg.max_temp_limit_c,
                45.0..=135.0,
                1.0,
                75.0,
            )
            .unit(" °C", UnitDomain::TempC)
            .safe_zone(78.0, 95.0)
            .presets(&[
                PresetChip::new(lang.pick("65°C 저온안정", "65°C Cool"), 65.0),
                PresetChip::new(lang.pick("75°C 표준권장", "75°C Recommended"), 75.0),
                PresetChip::new(lang.pick("85°C 상한선", "85°C Limit"), 85.0),
            ])
            .show(ui, lang);
            state.cae.uq_cfg.target_max_temp_c = state.cae.pareto_cfg.max_temp_limit_c;

            ui.add_space(6.0);
            let draw_card_1 = |ui: &mut Ui, state: &mut AppState| {
                card_frame().show(ui, |ui| {
                    ui.label(
                        RichText::new(lang.pick(
                            "🎯 1. 가장 가볍고 시원한 방열판 찾기",
                            "🎯 1. Auto-Design Best Heatsink",
                        ))
                        .strong()
                        .color(Color32::from_rgb(52, 211, 153)),
                    );
                    ui.label(
                        RichText::new("Engine: NSGA-II Pareto (1,200+ evals)")
                            .size(10.0)
                            .monospace()
                            .color(Color32::from_rgb(110, 231, 183)),
                    );
                    ui.add_space(4.0);
                    if ui
                        .add(
                            egui::Button::new(
                                RichText::new(lang.pick(
                                    "⚡ 최적 방열판 자동 설계 & 3D 적용",
                                    "⚡ Auto-Find & Apply to 3D",
                                ))
                                .strong()
                                .color(Color32::WHITE),
                            )
                            .fill(Color32::from_rgb(16, 128, 86))
                            .min_size(Vec2::new(ui.available_width(), 30.0)),
                        )
                        .clicked()
                    {
                        if let Some(ref sol) = state.solution_3d {
                            if sol.total_heat_in_w > 1.0 {
                                state.cae.pareto_cfg.heat_load_w = sol.total_heat_in_w;
                            }
                        }
                        state.cae.pareto_cfg.t_ambient_c = state.scene_3d.t_ambient_k - 273.15;
                        let knee = run_pareto(state);
                        apply_pareto_design(state, &knee);
                        state.cae.sub_tab = CommercialSubTab::OptimizeAndTopo;
                    }
                    if let Some(ref pr) = state.cae.pareto_result {
                        let k = &pr.knee_design;
                        ui.label(
                            RichText::new(if lang == Lang::Ko { format!(
                                "★ 핀 {}개 · 높이 {:.0}mm · 풍속 {:.1}m/s → {:.1}°C (1D 모델, {:.0}g)",
                                k.fin_count,
                                k.fin_height_mm,
                                k.air_velocity_m_s,
                                k.t_max_c,
                                k.mass_g
                            ) } else { format!(
                                "★ {} fins · {:.0} mm high · {:.1} m/s → {:.1}°C (1D model, {:.0} g)",
                                k.fin_count,
                                k.fin_height_mm,
                                k.air_velocity_m_s,
                                k.t_max_c,
                                k.mass_g
                            ) })
                            .size(10.8)
                            .color(Color32::from_rgb(167, 243, 208)),
                        );
                        if ui
                            .small_button(lang.pick("3D 화면으로 이동 →", "Open 3D View →"))
                            .clicked()
                        {
                            state.tab = WorkspaceTab::Thermal3D;
                        }
                    }
                });
            };

            let draw_card_2 = |ui: &mut Ui, state: &mut AppState| {
                card_frame().show(ui, |ui| {
                    ui.label(
                        RichText::new(lang.pick(
                            "● 2. 양산 불량률(공차) 1초 점검",
                            "● 2. Mass-Production Yield Check",
                        ))
                        .strong()
                        .color(Color32::from_rgb(96, 165, 250)),
                    );
                    ui.label(
                        RichText::new("Engine: Monte Carlo 3σ · Cpk · Tornado")
                            .size(10.0)
                            .monospace()
                            .color(Color32::from_rgb(147, 197, 253)),
                    );
                    ui.add_space(4.0);
                    if ui
                        .add(
                            egui::Button::new(
                                RichText::new(lang.pick(
                                    "⚡ 대량생산 과열 불량률 진단",
                                    "⚡ Check 3σ Overheat Yield",
                                ))
                                .strong()
                                .color(Color32::WHITE),
                            )
                            .fill(Color32::from_rgb(37, 99, 235))
                            .min_size(Vec2::new(ui.available_width(), 30.0)),
                        )
                        .clicked()
                    {
                        run_uq(state);
                        state.cae.sub_tab = CommercialSubTab::OptimizeAndTopo;
                    }
                    if let Some(ref uq) = state.cae.uq_result {
                        let ok = uq.pass_probability_pct >= 99.0;
                        ui.label(
                            RichText::new(if lang == Lang::Ko { format!(
                                "{} 합격률 {:.1}% · 3σ 상한 {:.1}°C (Cpk {:.2})",
                                if ok { lang.pick("● 양산 안전:", "● Production-safe:") } else { lang.pick("⚠ 여유 부족:", "⚠ Low margin:") },
                                uq.pass_probability_pct,
                                uq.p99_7_three_sigma_c,
                                uq.cpk_index
                            ) } else { format!(
                                "{} yield {:.1}% · 3σ upper {:.1}°C (Cpk {:.2})",
                                if ok { lang.pick("● 양산 안전:", "● Production-safe:") } else { lang.pick("⚠ 여유 부족:", "⚠ Low margin:") },
                                uq.pass_probability_pct,
                                uq.p99_7_three_sigma_c,
                                uq.cpk_index
                            ) })
                            .size(10.8)
                            .color(if ok {
                                Color32::from_rgb(134, 239, 172)
                            } else {
                                Color32::from_rgb(253, 224, 71)
                            }),
                        );
                    }
                });
            };

            let draw_card_3 = |ui: &mut Ui, state: &mut AppState| {
                card_frame().show(ui, |ui| {
                    ui.label(
                        RichText::new(lang.pick(
                            "★ 3. AI 유기적 방열 형상 생성",
                            "★ 3. AI Organic Heat Spreader",
                        ))
                        .strong()
                        .color(Color32::from_rgb(251, 146, 60)),
                    );
                    ui.label(
                        RichText::new("Engine: 3D SIMP Topology (p=3)")
                            .size(10.0)
                            .monospace()
                            .color(Color32::from_rgb(253, 186, 116)),
                    );
                    ui.add_space(4.0);
                    if ui
                        .add(
                            egui::Button::new(
                                RichText::new(lang.pick(
                                    "⚡ 유기적 전열 형상 자동 조각",
                                    "⚡ Sculpt 3D Organic Mesh",
                                ))
                                .strong()
                                .color(Color32::WHITE),
                            )
                            .fill(Color32::from_rgb(217, 119, 6))
                            .min_size(Vec2::new(ui.available_width(), 30.0)),
                        )
                        .clicked()
                    {
                        match run_thermal_topology_opt(&state.cae.topo_cfg) {
                            Ok(res) => {
                                state.cae.topo_result = Some(res);
                                state.cae.sub_tab = CommercialSubTab::OptimizeAndTopo;
                            }
                            Err(e) => state.status_toast = e,
                        }
                    }
                    if let Some(ref tr) = state.cae.topo_result {
                        ui.horizontal_wrapped(|ui| {
                            ui.label(
                                RichText::new(if lang == Lang::Ko { format!(
                                    "초기 균일안 대비 컴플라이언스 −{:.0}% ({:.1}°C)",
                                    tr.compliance_reduction_pct, tr.solid_t_max_c
                                ) } else { format!(
                                    "Compliance −{:.0}% vs uniform start ({:.1}°C)",
                                    tr.compliance_reduction_pct, tr.solid_t_max_c
                                ) })
                                .size(10.8)
                                .color(Color32::from_rgb(254, 215, 170)),
                            );
                            if ui
                                .small_button(lang.pick("3D 보기", "3D View"))
                                .clicked()
                            {
                                state.cae.topo_preview_active = true;
                                state.cae.topo_dirty_gpu = true;
                                state.tab = WorkspaceTab::Thermal3D;
                            }
                        });
                    }
                });
            };

            if is_narrow {
                draw_card_1(ui, state);
                ui.add_space(6.0);
                draw_card_2(ui, state);
                ui.add_space(6.0);
                draw_card_3(ui, state);
            } else {
                ui.columns(3, |cols| {
                    draw_card_1(&mut cols[0], state);
                    draw_card_2(&mut cols[1], state);
                    draw_card_3(&mut cols[2], state);
                });
            }
        });
}

// ===========================================================================
// Sub-tab 1: 3D Navier-Stokes CFD, S2S Radiation, Battery Runaway, PCB/Joule
// ===========================================================================

fn draw_multiphysics_subtab(ui: &mut Ui, state: &mut AppState, lang: Lang) {
    draw_two_col_responsive(ui, state, lang, draw_mp_left, draw_mp_right);
}

fn draw_mp_left(ui: &mut Ui, state: &mut AppState, lang: Lang) {
    // Left column: 3D Navier-Stokes + Boussinesq + S2S Radiosity
    card_frame().show(ui, |ui| {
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
            SmartParam::new(
                "ns_cfd_vel",
                lang.pick("3D 입구 풍속", "3D Inlet Velocity"),
                &mut state.cae.cfd3d_cfg.inlet_velocity_m_s,
                0.0..=15.0,
                0.2,
                2.2,
            )
            .unit(" m/s", UnitDomain::VelocityMs)
            .safe_zone(5.5, 10.0)
            .presets(&[
                PresetChip::new(lang.pick("0 자연대류", "0 Natural"), 0.0),
                PresetChip::new(lang.pick("1.5 저소음", "1.5 Quiet"), 1.5),
                PresetChip::new(lang.pick("3.5 표준팬", "3.5 Std"), 3.5),
                PresetChip::new(lang.pick("7.5 서버팬", "7.5 Server"), 7.5),
            ])
            .show(ui, lang);
            ui.horizontal_wrapped(|ui| {
                ui.checkbox(
                    &mut state.cae.cfd3d_cfg.enable_buoyancy,
                    lang.pick("Boussinesq 부력", "Buoyancy"),
                );
                ui.separator();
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
 && state.current_solution().is_some()
 {
 state.request_study(StudyKind::Airflow3d);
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
                    RichText::new(if lang == Lang::Ko { format!(
                        "격자 {}×{}×{} | 최대속도 {:.2} m/s | 부력 상승 Wz {:.2} m/s | ΔP {:.2} Pa | 출구 최고온도 {:.1}°C | 유선 {}가닥",
                        c3.dims[0],
                        c3.dims[1],
                        c3.dims[2],
                        c3.max_speed_m_s,
                        c3.max_buoyancy_w_m_s,
                        c3.pressure_drop_pa,
                        c3.t_outlet_max_c,
                        c3.streamlines.len()
                    ) } else { format!(
                        "Grid {}×{}×{} | max speed {:.2} m/s | buoyant Wz {:.2} m/s | ΔP {:.2} Pa | hottest outlet air {:.1}°C | {} streamlines",
                        c3.dims[0],
                        c3.dims[1],
                        c3.dims[2],
                        c3.max_speed_m_s,
                        c3.max_buoyancy_w_m_s,
                        c3.pressure_drop_pa,
                        c3.t_outlet_max_c,
                        c3.streamlines.len()
                    ) })
                    .size(11.5)
                    .color(Color32::from_rgb(186, 230, 253)),
                );
                draw_cfd_state(ui, c3, lang);
            }
        });

    ui.add_space(10.0);

    // Surface-to-Surface View-Factor Radiation Card
    card_frame().show(ui, |ui| {
        ui.label(
            RichText::new(lang.pick(
                "표면 간 복사 형상계수(S2S View-Factor Radiosity)",
                "Surface-to-Surface View-Factor Radiosity",
            ))
            .strong()
            .size(13.5)
            .color(Color32::from_rgb(251, 191, 36)),
        );
        if ui
            .button(lang.pick(
                "▶ 3D 씬 S2S 복사 열교환 해석",
                "▶ Solve S2S Enclosure Radiosity",
            ))
            .clicked()
        {
            if let Some(sol) = state.current_solution() {
                state.cae.s2s_result = Some(analyze_scene_s2s_radiation(&state.scene_3d, &sol));
            }
        }
        if let Some(ref s2s) = state.cae.s2s_result {
            ui.add_space(4.0);
            ui.label(
                RichText::new(if lang == Lang::Ko { format!(
                    "패치 {}면 | 부품 간 순 복사 교환: {:.2} W | 외기 복사 방열: {:.2} W",
                    s2s.patches.len(),
                    s2s.total_inter_surface_w,
                    s2s.total_ambient_rad_w
                ) } else { format!(
                    "{} patches | net exchange between parts: {:.2} W | radiated to ambient: {:.2} W",
                    s2s.patches.len(),
                    s2s.total_inter_surface_w,
                    s2s.total_ambient_rad_w
                ) })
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

    ui.add_space(10.0);

    // PCB Thermal Via & Joule Heating + DELPHI CTM
    card_frame().show(ui, |ui| {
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
                    RichText::new(if lang == Lang::Ko { format!(
                        "PCB k_xy = {:.1} W/mK | k_z(비아 없음) = {:.2} -> k_z(비아 포함) = {:.2} W/mK ({:.1}× 향상)",
                        pr.k_xy_w_m_k,
                        pr.k_z_fr4_only_w_m_k,
                        pr.k_z_with_vias_w_m_k,
                        pr.k_z_enhancement_ratio
                    ) } else { format!(
                        "PCB k_xy = {:.1} W/mK | k_z (no vias) = {:.2} -> k_z (with vias) = {:.2} W/mK ({:.1}×)",
                        pr.k_xy_w_m_k,
                        pr.k_z_fr4_only_w_m_k,
                        pr.k_z_with_vias_w_m_k,
                        pr.k_z_enhancement_ratio
                    ) })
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
                    RichText::new(if lang == Lang::Ko { format!(
                        "전류밀도 {:.1} A/mm² | 열간저항 {:.3} mΩ | 줄발열 {:.2} W | 정상온도 {:.1}°C {}",
                        jr.current_density_a_mm2,
                        jr.electrical_resistance_mohm,
                        jr.joule_power_w,
                        jr.steady_temp_c,
                        if jr.thermal_runaway_warning { lang.pick("[과열 경고!]", "[OVERHEATING]") } else { lang.pick("[안전]", "[OK]") }
                    ) } else { format!(
                        "Current density {:.1} A/mm² | hot resistance {:.3} mΩ | Joule heat {:.2} W | steady {:.1}°C {}",
                        jr.current_density_a_mm2,
                        jr.electrical_resistance_mohm,
                        jr.joule_power_w,
                        jr.steady_temp_c,
                        if jr.thermal_runaway_warning { lang.pick("[과열 경고!]", "[OVERHEATING]") } else { lang.pick("[안전]", "[OK]") }
                    ) })
                    .size(11.2)
                    .color(if jr.thermal_runaway_warning {
                        Color32::from_rgb(248, 113, 113)
                    } else {
                        Color32::from_rgb(134, 239, 172)
                    }),
                );
            }
        });
}

fn draw_mp_right(ui: &mut Ui, state: &mut AppState, lang: Lang) {
    // Right column: EV/ESS Battery Thermal Runaway Arrhenius Propagation + DELPHI CTM
    card_frame().show(ui, |ui| {
        ui.label(
            RichText::new(lang.pick(
                "EV/ESS 리튬이온 배터리 열폭주 전파 (Arrhenius 반응역학)",
                "EV/ESS Li-Ion Battery Thermal Runaway Propagation (Arrhenius)",
            ))
            .strong()
            .size(13.5)
            .color(Color32::from_rgb(248, 113, 113)),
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
                        Color32::from_rgb(74, 222, 128)
                    } else {
                        Color32::from_rgb(252, 165, 165)
                    }),
            );
            ui.add_space(4.0);
            draw_battery_runaway_chart(ui, br);
        }
    });

    ui.add_space(10.0);

    // JEDEC JESD15-3 2-Resistor & JESD15-4 DELPHI CTM Card
    card_frame().show(ui, |ui| {
            ui.label(
                RichText::new(lang.pick(
                    "JEDEC JESD15-3 2-저항 & JESD15-4 DELPHI 콤팩트 열모델(CTM)",
                    "JEDEC JESD15-3 2-Resistor & JESD15-4 DELPHI Compact Thermal Model",
                ))
                .strong()
                .size(13.5)
                .color(Color32::from_rgb(56, 189, 248)),
            );
            if ui
                .button(lang.pick("▶ 현재 3D 모델에서 DELPHI CTM 추출", "▶ Extract DELPHI CTM"))
                .clicked()
            {
                if let Some(sol) = state.current_solution() {
                    state.cae.delphi_ctm = Some(extract_delphi_ctm(&state.scene_3d, &sol));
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
                    .color(Color32::from_rgb(186, 230, 253)),
                );
            }
        });
}

// ===========================================================================
// Sub-tab 2: NSGA-II Pareto Optimization, Monte Carlo UQ & SIMP Topology Opt
// ===========================================================================

fn draw_optimize_subtab(ui: &mut Ui, state: &mut AppState, lang: Lang) {
    draw_two_col_responsive(ui, state, lang, draw_opt_left, draw_opt_right);
}

fn draw_opt_left(ui: &mut Ui, state: &mut AppState, lang: Lang) {
    // Left: NSGA-II Multi-Objective Pareto + SIMP Topology Optimization
    card_frame().show(ui, |ui| {
            ui.label(
                RichText::new(lang.pick(
                    "다목적 NSGA-II 파레토 최적화 (질량·압력강하·최고온도 동시 최적화)",
                    "NSGA-II Multi-Objective Pareto Optimizer (Mass · ΔP · Tmax)",
                ))
                .strong()
                .size(13.5)
                .color(Color32::from_rgb(52, 211, 153)),
            );
            SmartParam::new(
                "pareto_heat_w",
                lang.pick("설계 발열량", "Design Heat Load"),
                &mut state.cae.pareto_cfg.heat_load_w,
                10.0..=500.0,
                5.0,
                95.0,
            )
            .unit(" W", UnitDomain::PowerW)
            .safe_zone(125.0, 260.0)
            .presets(&[
                PresetChip::new("35W", 35.0),
                PresetChip::new("65W", 65.0),
                PresetChip::new("125W", 125.0),
                PresetChip::new("250W", 250.0),
            ])
            .show(ui, lang);
            SmartParam::new(
                "pareto_tmax_c",
                lang.pick("목표 최고온도 상한", "Target Max Temp Limit"),
                &mut state.cae.pareto_cfg.max_temp_limit_c,
                40.0..=150.0,
                1.0,
                78.0,
            )
            .unit(" °C", UnitDomain::TempC)
            .safe_zone(78.0, 95.0)
            .presets(&[
                PresetChip::new("65°C", 65.0),
                PresetChip::new("75°C", 75.0),
                PresetChip::new("85°C", 85.0),
            ])
            .show(ui, lang);
            if ui
                .add(
                    egui::Button::new(
                        RichText::new(lang.pick(
                            "▶ 다목적 NSGA-II 파레토 탐색 실행",
                            "▶ Run NSGA-II Pareto Search",
                        ))
                        .strong()
                        .color(Color32::WHITE),
                    )
                    .fill(Color32::from_rgb(16, 128, 86)),
                )
                .clicked()
            {
                run_pareto(state);
            }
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
                ui.horizontal_wrapped(|ui| {
                    if ui
                        .small_button(lang.pick(
                            "★ 균형 최적안을 3D 방열판에 즉시 적용",
                            "★ Apply Knee Design to 3D",
                        ))
                        .clicked()
                    {
                        apply_pareto_design(state, k);
                        state.status_toast = lang
                            .pick(
                                "파레토 최적 방열판 설계안을 3D 모델에 적용했습니다 — 3D 해석 중...",
                                "Applied the Pareto knee design to the 3D model — solving...",
                            )
                            .into();
                    }
                    if ui
                        .small_button(lang.pick(
                            "🚀 Kreate에 최적 방열판 생성",
                            "🚀 Push Optimal Heatsink to Kreate",
                        ))
                        .clicked()
                    {
                        if let Some(ep) = kthermo_kreate::bridge_client::discover_kreate() {
                            state.kreate_endpoint = Some(ep.clone());
                            match kthermo_kreate::bridge_client::push_pareto_best_to_kreate(
                                &ep,
                                &state.cae.pareto_run_cfg,
                                k,
                            ) {
                                Ok(_) => {
                                    state.status_toast = lang
                                        .pick(
                                            "NSGA-II 파레토 최적 방열판을 Kreate 씬에 생성했습니다!",
                                            "Pushed NSGA-II Pareto optimal heatsink into Kreate!",
                                        )
                                        .into();
                                }
                                Err(e) => state.status_toast = e,
                            }
                        } else {
                            state.status_toast = lang
                                .pick(
                                    "실행 중인 Kreate가 감지되지 않았습니다. Kreate를 먼저 실행해 주세요.",
                                    "No running Kreate bridge detected. Launch Kreate first.",
                                )
                                .into();
                        }
                    }
                });
                ui.add_space(4.0);
                draw_pareto_scatter(ui, pr);
            }
        });

    ui.add_space(10.0);

    // 3D SIMP Thermal Topology Optimization Card
    card_frame().show(ui, |ui| {
            ui.label(
                RichText::new(lang.pick(
                    "3D 열 위상 최적화 (SIMP p=3 → 유기적 전열 형상 생성 · Kreate 전송)",
                    "3D SIMP Thermal Topology Optimization (Organic Heat Spreader → Kreate)",
                ))
                .strong()
                .size(13.5)
                .color(Color32::from_rgb(251, 146, 60)),
            );
            let mut vf_pct = (state.cae.topo_cfg.volume_fraction * 100.0).round();
            if SmartParam::new(
                "simp_vol_pct",
                lang.pick("목표 소재 체적률", "Target Volume Fraction"),
                &mut vf_pct,
                18.0..=65.0,
                2.0,
                38.0,
            )
            .unit(" %", UnitDomain::Percent)
            .decimals(0)
            .presets(&[
                PresetChip::new(lang.pick("25% 초경량", "25% Light"), 25.0),
                PresetChip::new(lang.pick("38% 표준", "38% Std"), 38.0),
                PresetChip::new(lang.pick("50% 고강성", "50% Dense"), 50.0),
            ])
            .show(ui, lang)
            .any()
            {
                state.cae.topo_cfg.volume_fraction = (vf_pct / 100.0).clamp(0.18, 0.65);
            }
            ui.horizontal_wrapped(|ui| {
                ui.label(lang.pick("반복 횟수:", "Iterations:"));
                ui.add(egui::DragValue::new(&mut state.cae.topo_cfg.iterations).range(8..=24));
                if ui
                    .add(
                        egui::Button::new(
                            RichText::new(lang.pick("▶ SIMP 위상최적화 실행", "▶ Run 3D SIMP"))
                                .strong()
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
                    RichText::new(if lang == Lang::Ko { format!(
                        "열 컴플라이언스 {:.1}% 저감 ({:.1} -> {:.1}) | 달성 체적률 {:.1}% | 최고온도 {:.1}°C | 추출 삼각형 {}개",
                        tr.compliance_reduction_pct,
                        tr.initial_compliance,
                        tr.final_compliance,
                        tr.achieved_volume_fraction * 100.0,
                        tr.solid_t_max_c,
                        tr.extracted_mesh.indices.len()
                    ) } else { format!(
                        "Thermal compliance −{:.1}% ({:.1} -> {:.1}) | volume fraction {:.1}% | peak {:.1}°C | {} triangles",
                        tr.compliance_reduction_pct,
                        tr.initial_compliance,
                        tr.final_compliance,
                        tr.achieved_volume_fraction * 100.0,
                        tr.solid_t_max_c,
                        tr.extracted_mesh.indices.len()
                    ) })
                    .size(11.2)
                    .color(Color32::from_rgb(254, 215, 170)),
                );
                ui.horizontal_wrapped(|ui| {
                    if ui
                        .button(lang.pick("3D 뷰포트에서 유기 형상 보기", "Preview Organic Mesh in 3D"))
                        .clicked()
                    {
                        state.cae.topo_preview_active = true;
                        state.cae.topo_dirty_gpu = true;
                        state.tab = WorkspaceTab::Thermal3D;
                    }
                    if ui
                        .button(lang.pick("🚀 Kreate에 유기 형상 전송", "🚀 Push Organic Mesh to Kreate"))
                        .clicked()
                    {
                        if let Some(ep) = kthermo_kreate::bridge_client::discover_kreate() {
                            state.kreate_endpoint = Some(ep.clone());
                            match kthermo_kreate::bridge_client::push_topology_to_kreate(
                                &ep,
                                tr,
                                state.colormap,
                            ) {
                                Ok((p, _)) => {
                                    state.status_toast = format!(
                                        "{} ({})",
                                        lang.pick(
                                            "3D SIMP 유기 형상을 Kreate에 임포트했습니다!",
                                            "Imported the 3D SIMP shape into Kreate",
                                        ),
                                        p.display()
                                    );
                                }
                                Err(e) => state.status_toast = e,
                            }
                        } else {
                            state.status_toast = lang
                                .pick(
                                    "실행 중인 Kreate가 감지되지 않았습니다. Kreate를 먼저 실행해 주세요.",
                                    "No running Kreate bridge detected. Launch Kreate first.",
                                )
                                .into();
                        }
                    }
                    if ui
                        .button(lang.pick("STL 파일로 저장", "Export STL"))
                        .clicked()
                    {
                        #[cfg(not(target_os = "android"))]
                        let target = rfd::FileDialog::new()
                            .set_file_name("kthermo_topology_opt.stl")
                            .add_filter("STL", &["stl"])
                            .save_file();
                        #[cfg(target_os = "android")]
                        let target = Some(std::env::temp_dir().join("kthermo_topology_opt.stl"));
                        if let Some(out_p) = target {
                            match std::fs::write(&out_p, ascii_stl_mm(&tr.extracted_mesh)) {
                                Ok(()) => {
                                    state.status_toast = format!(
                                        "{}: {}",
                                        lang.pick("위상최적화 STL(mm) 저장 완료", "Topology STL (mm) saved"),
                                        out_p.display()
                                    );
                                    state.last_exported_path = Some(out_p);
                                }
                                Err(e) => {
                                    state.status_toast = format!(
                                        "{}: {e}",
                                        lang.pick("STL 저장 실패", "Cannot save the STL file")
                                    );
                                }
                            }
                        }
                    }
                });
                ui.add_space(4.0);
                draw_compliance_curve(ui, &tr.compliance_history);
            }
        });
}

fn draw_opt_right(ui: &mut Ui, state: &mut AppState, lang: Lang) {
    // Right: Monte Carlo Uncertainty Quantification (UQ) & Tornado Sensitivity
    card_frame().show(ui, |ui| {
            ui.label(
                RichText::new(lang.pick(
                    "몬테카를로 공차 해석(UQ 3σ/Cpk) & 토네이도 민감도 차트",
                    "Monte Carlo Uncertainty Quantification (3σ/Cpk) & Tornado Sensitivity",
                ))
                .strong()
                .size(13.5)
                .color(Color32::from_rgb(96, 165, 250)),
            );
            SmartUsizeParam::new(
                "uq_samples",
                lang.pick("몬테카를로 샘플 수", "Monte Carlo Samples"),
                &mut state.cae.uq_cfg.n_samples,
                100..=3000,
                100,
                1000,
            )
            .presets(&[("500", 500), ("1000", 1000), ("2500", 2500)])
            .show(ui, lang);
            SmartParam::new(
                "uq_target_t",
                lang.pick("허용 최고온도 규격 상한", "Spec Upper Temp Limit"),
                &mut state.cae.uq_cfg.target_max_temp_c,
                40.0..=150.0,
                1.0,
                85.0,
            )
            .unit(" °C", UnitDomain::TempC)
            .safe_zone(85.0, 105.0)
            .presets(&[
                PresetChip::new("75°C", 75.0),
                PresetChip::new("85°C", 85.0),
                PresetChip::new("100°C", 100.0),
            ])
            .show(ui, lang);
            if ui
                .add(
                    egui::Button::new(
                        RichText::new(lang.pick(
                            "▶ 몬테카를로 UQ 3σ 공차 해석 실행",
                            "▶ Run Monte Carlo 3σ UQ",
                        ))
                        .strong()
                        .color(Color32::WHITE),
                    )
                    .fill(Color32::from_rgb(37, 99, 235)),
                )
                .clicked()
            {
                run_uq(state);
            }
            if let Some(ref uq) = state.cae.uq_result {
                ui.add_space(6.0);
                ui.label(
                    RichText::new(if lang == Lang::Ko { format!(
                        "평균 {:.1}°C ± {:.2}°C | 95% 분위 {:.1}°C | 3σ 상한 {:.1}°C | 합격 확률 {:.1}% | Cpk = {:.2}",
                        uq.mean_temp_c,
                        uq.std_dev_c,
                        uq.p95_temp_c,
                        uq.p99_7_three_sigma_c,
                        uq.pass_probability_pct,
                        uq.cpk_index
                    ) } else { format!(
                        "Mean {:.1}°C ± {:.2}°C | 95th pct {:.1}°C | 3σ upper {:.1}°C | Pass {:.1}% | Cpk = {:.2}",
                        uq.mean_temp_c,
                        uq.std_dev_c,
                        uq.p95_temp_c,
                        uq.p99_7_three_sigma_c,
                        uq.pass_probability_pct,
                        uq.cpk_index
                    ) })
                    .size(11.5)
                    .color(if uq.pass_probability_pct >= 99.0 {
                        Color32::from_rgb(74, 222, 128)
                    } else if uq.pass_probability_pct >= 90.0 {
                        Color32::from_rgb(250, 204, 21)
                    } else {
                        Color32::from_rgb(248, 113, 113)
                    }),
                );
                ui.add_space(6.0);
                ui.label(
                    RichText::new(lang.pick("온도 분포 히스토그램", "Temperature Distribution Histogram"))
                        .size(11.0)
                        .color(Color32::from_rgb(148, 163, 184)),
                );
                draw_uq_histogram(ui, uq, state.cae.uq_limit_c);
                ui.add_space(8.0);
                ui.label(
                    RichText::new(lang.pick("토네이도 민감도 순위 (±2σ 영향도)", "Tornado Sensitivity Ranking (±2σ Swing)"))
                        .size(11.0)
                        .color(Color32::from_rgb(148, 163, 184)),
                );
                draw_tornado_chart(ui, uq, lang);
            }
        });
}

// ===========================================================================
// Sub-tab 3: Enterprise Exports (VTK / FMI / PDF), FLIR Overlay, 2D Cut-Plane & GPU Compute
// ===========================================================================

fn draw_interop_subtab(ui: &mut Ui, state: &mut AppState, lang: Lang) {
    draw_two_col_responsive(ui, state, lang, draw_interop_left, draw_interop_right);
}

fn draw_interop_left(ui: &mut Ui, state: &mut AppState, lang: Lang) {
    // Left: Standard CAE Exports + Stretched Grid Audit + WGSL GPU Compute
    card_frame().show(ui, |ui| {
        ui.label(
            RichText::new(lang.pick(
                "상용 CAE 표준 내보내기 (ParaView VTK · FMI 2.0 FMU · 결재 PDF)",
                "Enterprise CAE Exporters (ParaView VTK · FMI 2.0 FMU · Approval PDF)",
            ))
            .strong()
            .size(13.5)
            .color(Color32::from_rgb(56, 189, 248)),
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
                if let Some(ref sol) = state.current_solution() {
                    #[cfg(not(target_os = "android"))]
                    let target = rfd::FileDialog::new()
                        .set_file_name("kthermo_volume_field.vtk")
                        .add_filter("ParaView VTK", &["vtk"])
                        .save_file();
                    #[cfg(target_os = "android")]
                    let target = Some(std::env::temp_dir().join("kthermo_volume_field.vtk"));
                    if let Some(p) = target {
                        match export_vtk_volume(sol, &p) {
                            Ok(()) => {
                                state.last_exported_path = Some(p.clone());
                                state.status_toast = format!(
                                    "{}: {}",
                                    lang.pick("ParaView VTK 저장 완료", "ParaView VTK saved"),
                                    p.display()
                                );
                            }
                            Err(e) => state.status_toast = e,
                        }
                    }
                }
            }
            if ui
                .button(lang.pick("FMI 2.0 FMU (Simulink/Modelica)", "Export FMI 2.0 FMU"))
                .clicked()
            {
                // Reuse the network of the current inputs; extracting one takes a few seconds.
                let rc = state
                    .rc_network
                    .clone()
                    .map_or_else(|| extract_rc_thermal_network(&state.scene_3d, 4), Ok)
                    .map_err(|e| {
                        state.status_toast =
                            format!("{}: {e}", lang.pick("RC 추출 오류", "RC extraction failed"));
                    });
                if let Ok(rc) = rc {
                    #[cfg(not(target_os = "android"))]
                    let target_dir = rfd::FileDialog::new().pick_folder();
                    #[cfg(target_os = "android")]
                    let target_dir = Some(std::env::temp_dir().join("kthermo_fmi2_fmu"));
                    if let Some(dir) = target_dir {
                        match export_fmi2_model(&state.scene_3d.title, &rc, &dir) {
                            Ok((xml, c)) => {
                                state.last_exported_path = Some(dir);
                                state.status_toast = format!(
                                    "{}: {xml} & {c}",
                                    lang.pick("FMI 2.0 모델 생성 완료", "FMI 2.0 model written")
                                );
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
                if let Some(ref sol) = state.current_solution() {
                    #[cfg(not(target_os = "android"))]
                    let target = rfd::FileDialog::new()
                        .set_file_name("kthermo_approval_report.pdf")
                        .add_filter("PDF Document", &["pdf"])
                        .save_file();
                    #[cfg(target_os = "android")]
                    let target = Some(std::env::temp_dir().join("kthermo_approval_report.pdf"));
                    if let Some(p) = target {
                        match export_pdf_report(
                            &state.scene_3d,
                            sol,
                            &state.cae.pdf_doc_id,
                            &state.cae.pdf_engineer,
                            &p,
                        ) {
                            Ok(()) => {
                                state.last_exported_path = Some(p.clone());
                                state.status_toast = format!(
                                    "{}: {}",
                                    lang.pick("결재용 PDF 저장 완료", "Approval PDF saved"),
                                    p.display()
                                );
                            }
                            Err(e) => state.status_toast = e,
                        }
                    }
                }
            }
        });
        #[cfg(not(target_os = "android"))]
        if let Some(ref saved_p) = state.last_exported_path.clone() {
            ui.add_space(4.0);
            ui.horizontal_wrapped(|ui| {
                if ui
                    .small_button(lang.pick("▣ 저장한 파일 바로 열기", "▣ Open Saved File"))
                    .on_hover_text(saved_p.display().to_string())
                    .clicked()
                {
                    if let Err(e) = open_path_in_os(saved_p) {
                        state.status_toast = format!(
                            "{}: {e}",
                            lang.pick("파일 열기 오류", "Cannot open the file")
                        );
                    }
                }
                ui.label(
                    RichText::new(
                        saved_p
                            .file_name()
                            .and_then(|n| n.to_str())
                            .unwrap_or("saved"),
                    )
                    .size(10.5)
                    .color(Color32::from_rgb(148, 163, 184)),
                );
            });
        }
    });

    ui.add_space(10.0);

    // Stretched Grid & WGSL GPU Compute Benchmark Card
    card_frame().show(ui, |ui| {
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
                        "GPU: {} | {} {} × {} {} = {:.1} ms ({:.1} Mcells/s) | Tmax {:.1}°C ({} ±{:.2} K)",
                        gb.adapter_info,
                        gb.total_cells,
                        lang.pick("셀", "cells"),
                        gb.iterations,
                        lang.pick("회", "sweeps"),
                        gb.elapsed_ms,
                        gb.throughput_mcells_per_s,
                        gb.t_max_c,
                        if gb.is_converged() {
                            lang.pick("정상상태 수렴", "steady state")
                        } else {
                            lang.pick("미수렴", "NOT converged")
                        },
                        gb.error_estimate_k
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
                let g = StretchedGrid3D::for_scene(&state.scene_3d);
                state.cae.stretched_grid_info =
                    Some((g.x.len(), g.y.len(), g.z.len(), g.max_stretch_ratio()));
            }
            if let Some((nx, ny, nz, ratio)) = state.cae.stretched_grid_info {
                ui.label(
                    RichText::new(if lang == Lang::Ko { format!(
                        "경계 스냅 격자: {nx}×{ny}×{nz} ({}셀) | 최대 인접 신장률: {ratio:.2}× (해석에 쓰는 격자)",
                        nx * ny * nz
                    ) } else { format!(
                        "Boundary-snapped grid: {nx}×{ny}×{nz} ({} cells) | max stretch ratio {ratio:.2}× (the grid the solver uses)",
                        nx * ny * nz
                    ) })
                    .size(11.2)
                    .color(Color32::from_rgb(134, 239, 172)),
                );
            }
        });
}

fn compare_with_flir(
    state: &mut AppState,
    sol: &ThermalSolution3D,
    csv: &str,
    file: Option<String>,
) {
    let (axis, frac) = (state.cae.cut_plane_axis, state.cae.cut_plane_frac);
    match compare_flir_csv(sol, csv, axis, frac) {
        Ok(cmp) => {
            state.cae.flir_result = Some(cmp);
            state.cae.flir_file = file;
            state.cae.cut_plane_2d = Some(extract_cut_plane_2d(sol, axis, frac));
        }
        Err(e) => {
            state.cae.flir_result = None;
            state.status_toast = e;
        }
    }
}

fn draw_interop_right(ui: &mut Ui, state: &mut AppState, lang: Lang) {
    // Right: FLIR Radiometric CSV Overlay Comparison + 2D Cut-Plane Heatmap
    card_frame().show(ui, |ui| {
            ui.label(
                RichText::new(lang.pick(
                    "FLIR 열화상 실측 CSV 비교 오차맵(ΔT / RMSE) & 2D 단면 컨투어",
                    "FLIR Thermal Camera CSV Error Map (ΔT / RMSE) & 2D Cut-Plane Contour",
                ))
                .strong()
                .size(13.5)
                .color(Color32::from_rgb(251, 191, 36)),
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
                    if let Some(ref sol) = state.current_solution() {
                        state.cae.cut_plane_2d = Some(extract_cut_plane_2d(
                            sol,
                            state.cae.cut_plane_axis,
                            state.cae.cut_plane_frac,
                        ));
                    }
                }
                #[cfg(not(target_os = "android"))]
                if ui
                    .button(lang.pick("📂 실측 CSV 불러와 비교", "📂 Compare Measured CSV"))
                    .on_hover_text(lang.pick(
                        "열화상 카메라에서 내보낸 °C 온도 행렬(CSV)을 선택한 단면과 비교합니다",
                        "Compares a °C matrix exported from a thermal camera with the selected slice",
                    ))
                    .clicked()
                {
                    if let Some(sol) = state.current_solution() {
                        if let Some(p) = rfd::FileDialog::new()
                            .add_filter("CSV", &["csv", "txt", "tsv"])
                            .pick_file()
                        {
                            let name = p.file_name().map(|n| n.to_string_lossy().into_owned());
                            match std::fs::read(&p) {
                                Ok(bytes) => {
                                    let csv = String::from_utf8_lossy(&bytes);
                                    compare_with_flir(state, &sol, &csv, name);
                                }
                                Err(e) => {
                                    state.status_toast = format!(
                                        "{}: {e}",
                                        lang.pick("파일 열기 오류", "Cannot open the file")
                                    );
                                }
                            }
                        }
                    }
                }
                if ui
                    .button(lang.pick("합성 데이터 데모", "Synthetic Demo"))
                    .on_hover_text(lang.pick(
                        "해석 결과에 가상의 센서 잡음을 더한 예시 데이터로 기능만 시연합니다 (실측 검증 아님)",
                        "Shows the tool with the simulated field plus artificial sensor noise (not a validation)",
                    ))
                    .clicked()
                {
                    if let Some(sol) = state.current_solution() {
                        let csv = generate_demo_flir_csv(
                            &sol,
                            state.cae.cut_plane_axis,
                            state.cae.cut_plane_frac,
                        );
                        compare_with_flir(state, &sol, &csv, None);
                    }
                }
            });
            if let Some(ref fl) = state.cae.flir_result {
                ui.add_space(4.0);
                ui.label(
                    RichText::new(match state.cae.flir_file {
                        Some(ref f) => format!("{}: {f}", lang.pick("실측 파일", "Measured file")),
                        None => lang
                            .pick(
                                "⚠ 합성 데모 데이터(해석값 + 가상 잡음)와의 비교이며 실측 검증이 아닙니다",
                                "⚠ Synthetic demo data (simulation + artificial noise), not a measurement",
                            )
                            .into(),
                    })
                    .size(11.3)
                    .color(Color32::from_rgb(251, 146, 60)),
                );
                ui.label(
                    RichText::new(if lang == Lang::Ko { format!(
                        "RMSE = {:.2}°C | MAE = {:.2}°C | 최대 오차 {:.2}°C | 비교 데이터 Tmax {:.1}°C vs 해석 {:.1}°C",
                        fl.rmse_c,
                        fl.mae_c,
                        fl.max_abs_err_c,
                        fl.measured_max_c,
                        fl.simulated_max_c
                    ) } else { format!(
                        "RMSE = {:.2}°C | MAE = {:.2}°C | max error {:.2}°C | reference Tmax {:.1}°C vs simulated {:.1}°C",
                        fl.rmse_c,
                        fl.mae_c,
                        fl.max_abs_err_c,
                        fl.measured_max_c,
                        fl.simulated_max_c
                    ) })
                    .size(11.3)
                    .color(Color32::from_rgb(253, 224, 71)),
                );
            }
            if let Some(ref sl) = state.cae.cut_plane_2d {
                ui.add_space(6.0);
                draw_cut_plane_heatmap(ui, sl, state.colormap);
            }
        });
}

// ===========================================================================
// Reusable Interactive Vector Charts (Battery Runaway, Pareto, UQ, Tornado, Cut-Plane)
// ===========================================================================

fn draw_battery_runaway_chart(ui: &mut Ui, res: &BatteryRunawayResult) {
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
        Color32::from_rgb(248, 113, 113),
    );

    let palette = [
        Color32::from_rgb(239, 68, 68),
        Color32::from_rgb(251, 146, 60),
        Color32::from_rgb(250, 204, 21),
        Color32::from_rgb(52, 211, 153),
        Color32::from_rgb(56, 189, 248),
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
        Color32::from_rgb(148, 163, 184),
    );
    p.text(
        Pos2::new(plot.right(), plot.bottom() + 4.0),
        egui::Align2::RIGHT_TOP,
        format!("{t_max:.0} s"),
        egui::FontId::proportional(9.5),
        Color32::from_rgb(148, 163, 184),
    );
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
        Color32::from_rgb(148, 163, 184),
    );
    p.text(
        Pos2::new(plot.right(), plot.bottom() + 4.0),
        egui::Align2::RIGHT_TOP,
        format!("Mass {m_hi:.0} g"),
        egui::FontId::proportional(9.5),
        Color32::from_rgb(148, 163, 184),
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
            Color32::from_rgb(56, 189, 248)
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
            Color32::from_rgb(148, 163, 184),
        );
        p.text(
            Pos2::new(plot.right(), plot.bottom() + 4.0),
            egui::Align2::RIGHT_TOP,
            format!("{:.1}°C", last.0),
            egui::FontId::proportional(9.5),
            Color32::from_rgb(148, 163, 184),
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

/// ASCII STL in millimetres, the unit slicers and CAD importers assume for the unitless format.
fn ascii_stl_mm(mesh: &kthermo_core::mesh3d::TriMesh) -> String {
    use std::fmt::Write;
    let mut s = String::with_capacity(mesh.indices.len() * 200);
    s.push_str("solid kthermo_topology\n");
    for tri in &mesh.indices {
        let [a, b, c] = tri.map(|i| glam::Vec3::from_array(mesh.positions[i as usize]) * 1000.0);
        let n = (b - a).cross(c - a).normalize_or_zero();
        let _ = writeln!(s, "  facet normal {:.6} {:.6} {:.6}", n.x, n.y, n.z);
        s.push_str("    outer loop\n");
        for p in [a, b, c] {
            let _ = writeln!(s, "      vertex {:.6} {:.6} {:.6}", p.x, p.y, p.z);
        }
        s.push_str("    endloop\n  endfacet\n");
    }
    s.push_str("endsolid kthermo_topology\n");
    s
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
            // The shell lies inside the opaque parts; without see-through mode nothing appears.
            state.xray_mode = true;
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
        .stroke(Stroke::new(1.0, Color32::from_rgb(56, 189, 248)))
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
                    .color(Color32::from_rgb(125, 211, 252)),
                );
                for (ki, lbl) in [
                    (0, lang.pick("열유속 [W/m²]", "Flux [W/m²]")),
                    (1, lang.pick("고정온도 [°C]", "Fixed T [°C]")),
                    (2, lang.pick("대류 h [W/m²K]", "Conv h")),
                    (3, lang.pick("단열", "Adiabatic")),
                ] {
                    if ui
                        .selectable_value(&mut state.cae.quick_bc_kind_idx, ki, lbl)
                        .changed()
                    {
                        // 15 000 W/m² must not turn into 15 000 °C.
                        if let Some(&(value, _)) = QUICK_BC.get(ki) {
                            state.cae.quick_bc_val = value;
                        }
                    }
                }
                if let Some(&(_, speed)) = QUICK_BC.get(state.cae.quick_bc_kind_idx) {
                    ui.add(egui::DragValue::new(&mut state.cae.quick_bc_val).speed(speed));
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
                            t_k: (state.cae.quick_bc_val + 273.15).max(1.0),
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

#[cfg(test)]
mod tests {
    use super::*;
    use kthermo_core::solver3d::solve_thermal_3d;

    #[test]
    fn an_unsteady_airflow_is_labelled_as_a_time_average() {
        let st = AppState::default();
        let cfg = Cfd3DConfig {
            n_steps: 2,
            ..Default::default()
        };
        let sol = st.solution_3d.as_ref().unwrap();
        let mut cfd = kthermo_core::cfd3d::solve_cfd_3d_navier_stokes(sol, &cfg).unwrap();
        assert!(!cfd.converged, "two steps cannot reach a steady state");
        assert!(cfd_state_text(&cfd, Lang::Ko).contains("시간 평균값"));
        assert!(cfd_state_text(&cfd, Lang::En).contains("time average"));
        cfd.converged = true;
        assert!(!cfd_state_text(&cfd, Lang::En).contains("average"));
    }

    #[test]
    fn the_audited_grid_is_the_one_the_solver_uses() {
        let mut st = AppState::default();
        let g = StretchedGrid3D::for_scene(&st.scene_3d);
        assert_eq!(g.dims(), st.solution_3d.as_ref().unwrap().solver_dims);
        st.cae.stretched_grid_info = Some((1, 1, 1, 1.0));
        let scene = st.scene_3d.clone();
        st.replace_scene(scene, None);
        assert_eq!(st.cae.stretched_grid_info, None);
    }

    #[test]
    fn applying_a_pareto_design_uses_the_searched_settings_and_is_one_undo_step() {
        let mut st = AppState::default();
        let before = st.scene_3d.clone();
        let hp_before = st.heatsink_params.clone();
        st.cae.pareto_cfg.heat_load_w = 120.0;
        let knee = run_pareto(&mut st);
        st.cae.pareto_cfg.heat_load_w = 35.0;
        apply_pareto_design(&mut st, &knee);
        assert_eq!(st.scene_3d.bodies[0].heat_power_w, 120.0);
        assert_eq!(st.heatsink_params.fin_count, knee.fin_count);
        assert!(st.cae.pareto_result.is_some());
        st.undo_3d();
        assert_eq!(st.scene_3d.bodies.len(), before.bodies.len());
        assert_eq!(
            st.scene_3d.bodies[0].heat_power_w,
            before.bodies[0].heat_power_w
        );
        assert_eq!(st.heatsink_params.fin_count, hp_before.fin_count);
        assert!(st.undo_stack.is_empty());
    }

    #[test]
    fn tolerance_study_starts_from_the_solved_temperature_or_is_refused() {
        let base = MonteCarloUqConfig::default();
        let mut applied = 0;
        for preset in ThermalPreset3D::ALL {
            let sc = ThermalScene3D::from_preset(preset);
            let sol = solve_thermal_3d(&sc).unwrap();
            if let Some((cfg, res)) = uq_for_solution(&base, &sol, sc.t_ambient_k) {
                applied += 1;
                assert!((res.nominal_temp_c - (sol.t_max_k - 273.15)).abs() < 1.0);
                assert_eq!(cfg.nominal_power_w, sol.total_heat_in_w);
            }
        }
        assert!(applied >= 4, "only {applied} presets");
    }

    #[test]
    fn tolerance_study_without_a_solution_reports_instead_of_inventing() {
        let mut st = AppState::default();
        st.solution_3d = None;
        run_uq(&mut st);
        assert!(st.cae.uq_result.is_none());
        assert!(!st.status_toast.is_empty());
    }

    #[test]
    fn stl_is_written_in_millimetres_with_facet_normals() {
        let mesh = kthermo_core::mesh3d::TriMesh {
            positions: vec![[0.0, 0.0, 0.0], [0.02, 0.0, 0.0], [0.0, 0.01, 0.0]],
            normals: vec![[1.0, 0.0, 0.0]; 3],
            indices: vec![[0, 1, 2]],
        };
        let stl = ascii_stl_mm(&mesh);
        assert!(stl.contains("facet normal 0.000000 0.000000 1.000000"));
        assert!(stl.contains("vertex 20.000000 0.000000 0.000000"));
    }
}
