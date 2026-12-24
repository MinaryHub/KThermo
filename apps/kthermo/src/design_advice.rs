//! Design suggestions whose numbers come from an actual solve.
//!
//! Everything here is a pure function of the scene, so the UI can run it on a worker thread and
//! tests can check it without a window. Suggestions are evaluated by a steady solve on the
//! scene's own grid (capped at [`QUICK_GRID`]). A much coarser grid is not an option: thin parts
//! such as a CPU die fall between the cells, which silently removes their heat.

use std::sync::atomic::{AtomicBool, Ordering};

use kthermo_core::fluids::FluidKind;
use kthermo_core::hx::HeatsinkParams;
use kthermo_core::materials::SolidMaterialId;
use kthermo_core::mesh3d::ThermalScene3D;
use kthermo_core::optimize_uq::{
    pareto_to_heatsink_params, run_pareto_optimization, ParetoDesignPoint, ParetoOptConfig,
    ParetoOptResult,
};
use kthermo_core::solver3d::{solve_thermal_3d_with_progress, ThermalSolution3D};

/// Finest grid used for suggestions and for the live preview while a slider is dragged. All
/// presets are at or below it, so for them the numbers match the final solve.
const QUICK_GRID: usize = 40;

/// Candidates may miss the goal by this much and still count as meeting it.
const GOAL_TOLERANCE_C: f64 = 0.5;

#[derive(Clone, Debug)]
pub struct AutoTuneCandidate {
    pub badge_ko: String,
    pub badge_en: String,
    pub summary_ko: String,
    pub summary_en: String,
    /// Peak temperature from a steady solve of `scene` [°C].
    pub t_max_c: f64,
    pub meets_goal: bool,
    pub scene: ThermalScene3D,
    pub heatsink_override: Option<HeatsinkParams>,
}

#[derive(Clone, Debug)]
pub struct AutoTuneRequest {
    pub scene: ThermalScene3D,
    /// Set only while the scene really is the parametric heatsink; `None` keeps the user's bodies.
    pub heatsink: Option<HeatsinkParams>,
    pub pareto_cfg: ParetoOptConfig,
    pub goal_c: f64,
}

#[derive(Clone, Debug)]
pub struct AutoTuneOutcome {
    pub candidates: Vec<AutoTuneCandidate>,
    pub pareto: Option<(ParetoOptConfig, ParetoOptResult)>,
}

/// Steady version of `scene` that solves in a fraction of a second.
pub fn quick_scene(scene: &ThermalScene3D) -> ThermalScene3D {
    let mut sc = scene.clone();
    sc.grid_resolution = sc.grid_resolution.min(QUICK_GRID);
    sc.transient_duration_s = 0.0;
    sc
}

/// `(expected, resolved)` watts when the grid is too coarse to contain a heat source, so that the
/// solved field misses part of the load. `None` when the balance is fine or cannot be judged
/// (fixed temperatures and face conditions add heat of their own).
pub fn lost_heat_w(scene: &ThermalScene3D, sol: &ThermalSolution3D) -> Option<(f64, f64)> {
    let judged = scene.transient_duration_s <= 0.0
        && scene.face_bcs.is_empty()
        && scene.bodies.iter().all(|b| b.fixed_temperature_k.is_none());
    let expected: f64 = scene.bodies.iter().map(|b| b.heat_power_w).sum();
    (judged && expected > 0.0 && sol.total_heat_in_w < 0.95 * expected)
        .then_some((expected, sol.total_heat_in_w))
}

/// Peak temperature [°C] of a steady solve of `scene`.
pub fn steady_peak_c(scene: &ThermalScene3D, cancel: &AtomicBool) -> Result<f64, String> {
    let sc = quick_scene(scene);
    let sol =
        solve_thermal_3d_with_progress(&sc, Some(cancel), &|_, _| {}).map_err(|e| e.to_string())?;
    if let Some((want, got)) = lost_heat_w(&sc, &sol) {
        return Err(format!("grid too coarse: {got:.1} of {want:.1} W resolved"));
    }
    let t = sol.t_max_k - 273.15;
    if t.is_finite() {
        Ok(t)
    } else {
        Err("non-finite temperature".to_string())
    }
}

/// Rebuilds the parametric heatsink geometry while keeping every other setting of `prev`
/// (ambient, radiation, BCs, criteria, CFD, die power, custom materials, user probes …).
pub fn rebuild_heatsink_scene(prev: &ThermalScene3D, hp: &HeatsinkParams) -> ThermalScene3D {
    let fresh = ThermalScene3D::from_heatsink(hp);
    let mut next = prev.clone();
    next.bodies = fresh.bodies;
    for body in &mut next.bodies {
        let is_sink = body.name == "Heatsink_Base" || body.name.starts_with("Fin_");
        let template = prev
            .bodies
            .iter()
            .find(|b| b.name == body.name)
            .or_else(|| {
                body.name
                    .starts_with("Fin_")
                    .then(|| prev.bodies.iter().find(|b| b.name.starts_with("Fin_")))
                    .flatten()
            });
        let Some(old) = template else { continue };
        body.heat_power_w = old.heat_power_w;
        body.fixed_temperature_k = old.fixed_temperature_k;
        body.load_profile = old.load_profile.clone();
        if !is_sink {
            body.material = old.material;
        }
        if body.material == old.material {
            body.custom_material = old.custom_material.clone();
        }
    }
    let names: Vec<&str> = next.bodies.iter().map(|b| b.name.as_str()).collect();
    next.face_bcs.retain(|bc| {
        bc.body_name
            .as_deref()
            .is_none_or(|name| names.contains(&name))
    });
    next.contact_interfaces
        .retain(|c| names.contains(&c.body_a.as_str()) && names.contains(&c.body_b.as_str()));
    for probe in fresh.probes {
        match next.probes.iter_mut().find(|p| p.name == probe.name) {
            Some(p) => p.pos_m = probe.pos_m,
            None => next.probes.push(probe),
        }
    }
    next
}

fn set_channel_temperature(scene: &mut ThermalScene3D, t_c: f64) {
    for b in &mut scene.bodies {
        if b.fixed_temperature_k.is_some() {
            b.fixed_temperature_k = Some(t_c + 273.15);
        }
    }
}

fn set_convection(scene: &mut ThermalScene3D, h: f64) {
    scene.h_conv_w_m2_k = h;
    if scene.cfd.enabled {
        scene.cfd.inlet_velocity_m_s = ((h - 10.0) / 18.0).clamp(0.5, 14.0);
    }
}

fn is_replaceable_sink(b: &kthermo_core::mesh3d::BodyPart, with_pcb: bool) -> bool {
    b.heat_power_w <= 0.0
        && (matches!(
            b.material,
            SolidMaterialId::Aluminum6063 | SolidMaterialId::Stainless304
        ) || (with_pcb && b.material == SolidMaterialId::Fr4Pcb))
}

fn upgrade_sink_to_copper(scene: &mut ThermalScene3D, with_pcb: bool) {
    for b in &mut scene.bodies {
        if is_replaceable_sink(b, with_pcb) {
            b.material = SolidMaterialId::CopperC10200;
            b.custom_material = None;
        }
    }
}

/// True when the surroundings are hot gas and the part is cooled from inside (turbine blade).
pub fn is_internally_cooled_hot_part(scene: &ThermalScene3D) -> bool {
    scene.t_ambient_k > 500.0 && scene.bodies.iter().any(|b| b.fixed_temperature_k.is_some())
}

struct Proposal {
    badge: (&'static str, &'static str),
    what_ko: String,
    what_en: String,
    scene: ThermalScene3D,
    heatsink: Option<HeatsinkParams>,
}

/// Searches three alternatives that bring the peak temperature under `goal_c`.
///
/// Alternatives whose solve fails are left out instead of being listed with a guessed
/// temperature; if none can be solved the solver's error is returned.
pub fn propose_designs(
    req: &AutoTuneRequest,
    cancel: &AtomicBool,
    progress: &dyn Fn(u8),
) -> Result<AutoTuneOutcome, String> {
    if !req.goal_c.is_finite() {
        return Err("invalid goal temperature".into());
    }
    let mut pareto = None;
    let proposals = if let Some(ref hp) = req.heatsink {
        let (p, cfg, res) = heatsink_proposals(req, hp);
        pareto = Some((cfg, res));
        p
    } else if is_internally_cooled_hot_part(&req.scene) {
        hot_part_proposals(req, cancel, progress)?
    } else {
        assembly_proposals(req, cancel, progress)?
    };

    let mut candidates = Vec::new();
    let mut last_err = None;
    let n = proposals.len().max(1);
    for (i, p) in proposals.into_iter().enumerate() {
        if cancel.load(Ordering::Relaxed) {
            return Err("cancelled".into());
        }
        progress((70 + 30 * i / n) as u8);
        match steady_peak_c(&p.scene, cancel) {
            Ok(t) => {
                let meets_goal = t <= req.goal_c + GOAL_TOLERANCE_C;
                let (miss_ko, miss_en) = if meets_goal {
                    ("", "")
                } else {
                    (" · 목표 미달", " · misses goal")
                };
                candidates.push(AutoTuneCandidate {
                    badge_ko: p.badge.0.to_string(),
                    badge_en: p.badge.1.to_string(),
                    summary_ko: format!("{} → 예상 {t:.1}°C{miss_ko}", p.what_ko),
                    summary_en: format!("{} → Est. {t:.1}°C{miss_en}", p.what_en),
                    t_max_c: t,
                    meets_goal,
                    scene: p.scene,
                    heatsink_override: p.heatsink,
                });
            }
            Err(e) => last_err = Some(e),
        }
    }
    if candidates.is_empty() {
        return Err(last_err.unwrap_or_else(|| "no candidate could be solved".into()));
    }
    Ok(AutoTuneOutcome { candidates, pareto })
}

fn heatsink_proposals(
    req: &AutoTuneRequest,
    hp: &HeatsinkParams,
) -> (Vec<Proposal>, ParetoOptConfig, ParetoOptResult) {
    let q_w = req
        .scene
        .bodies
        .iter()
        .filter(|b| b.fixed_temperature_k.is_none())
        .map(|b| b.heat_power_w)
        .sum::<f64>()
        .max(1.0);
    let cfg = ParetoOptConfig {
        heat_load_w: q_w,
        t_ambient_c: req.scene.t_ambient_k - 273.15,
        max_temp_limit_c: req.goal_c,
        base_width_mm: hp.base_width_m * 1e3,
        base_length_mm: hp.base_length_m * 1e3,
        fin_count_range: (6, 26),
        fin_height_mm_range: (12.0, 60.0),
        velocity_m_s_range: (1.0, 7.5),
        ..req.pareto_cfg.clone()
    };
    let pr = run_pareto_optimization(&cfg);
    let pick = |limit_c: f64, key: &dyn Fn(&ParetoDesignPoint) -> f64| {
        pr.pareto_front
            .iter()
            .filter(|p| p.t_max_c <= limit_c)
            .min_by(|a, b| key(a).total_cmp(&key(b)))
            .cloned()
            .unwrap_or_else(|| pr.knee_design.clone())
    };
    let light = pick(req.goal_c, &|p| p.mass_g);
    let quiet = pick(req.goal_c + 2.0, &|p| p.air_velocity_m_s);
    let cool = pick(f64::INFINITY, &|p| p.t_max_c);

    let proposals = [
        (light, ("★ 경량·균형 추천", "★ Balanced Light"), false),
        (quiet, ("● 저소음·저풍속", "● Quiet Fan"), false),
        (cool, ("❄ 최대냉각(구리)", "❄ Max Cool (Cu)"), true),
    ]
    .into_iter()
    .map(|(pt, badge, copper)| {
        let mut params = pareto_to_heatsink_params(&cfg, &pt);
        if copper {
            params.material = SolidMaterialId::CopperC10200;
        }
        let mut scene = rebuild_heatsink_scene(&req.scene, &params);
        scene.cfd.enabled = true;
        scene.cfd.fluid = FluidKind::Air;
        scene.cfd.inlet_velocity_m_s = pt.air_velocity_m_s;
        scene.h_conv_w_m2_k = (14.0 + 16.0 * pt.air_velocity_m_s).clamp(18.0, 180.0);
        // The optimiser's mass is for aluminium; copper is 8940 / 2700 times denser.
        let mass_g = pt.mass_g * if copper { 3.3 } else { 1.0 };
        let (mat_ko, mat_en) = if copper {
            ("구리", "Cu")
        } else {
            ("Al6063", "Al6063")
        };
        let (n, h_mm, v) = (
            params.fin_count,
            params.fin_height_m * 1e3,
            pt.air_velocity_m_s,
        );
        Proposal {
            badge,
            what_ko: format!("{mat_ko} 핀 {n}개 · 높이 {h_mm:.0}mm · {v:.1}m/s · {mass_g:.0}g"),
            what_en: format!("{mat_en} {n} fins · {h_mm:.0}mm · {v:.1}m/s · {mass_g:.0}g"),
            scene,
            heatsink: Some(params),
        }
    })
    .collect();
    (proposals, cfg, pr)
}

/// Bisection for the warmest coolant that keeps a hot-gas part under the goal, plus film cooling.
fn hot_part_proposals(
    req: &AutoTuneRequest,
    cancel: &AtomicBool,
    progress: &dyn Fn(u8),
) -> Result<Vec<Proposal>, String> {
    let mut lo_c = 150.0_f64;
    let mut hi_c = (req.goal_c - 30.0).max(200.0);
    for i in 0..8 {
        progress((8 * i) as u8);
        let mid_c = 0.5 * (lo_c + hi_c);
        let mut test = req.scene.clone();
        set_channel_temperature(&mut test, mid_c);
        if steady_peak_c(&test, cancel)? > req.goal_c {
            hi_c = mid_c;
        } else {
            lo_c = mid_c;
        }
    }
    let bleed_c = lo_c.clamp(150.0, 900.0);
    let mut sc1 = req.scene.clone();
    set_channel_temperature(&mut sc1, bleed_c);

    let mut sc2 = req.scene.clone();
    sc2.h_conv_w_m2_k = (sc2.h_conv_w_m2_k * 0.72).max(180.0);
    let h2 = sc2.h_conv_w_m2_k;

    let mut sc3 = req.scene.clone();
    sc3.h_conv_w_m2_k = (sc3.h_conv_w_m2_k * 0.78).max(200.0);
    for b in &mut sc3.bodies {
        if let Some(tf) = b.fixed_temperature_k {
            b.fixed_temperature_k = Some((tf - 60.0).max(423.15));
        }
    }
    Ok(vec![
        Proposal {
            badge: ("★ ❄ 내부 블리드 냉각 최적화", "★ ❄ Internal Bleed Cooling"),
            what_ko: format!("내부 냉각채널 {bleed_c:.0}°C 설정"),
            what_en: format!("Coolant channels {bleed_c:.0}°C"),
            scene: sc1,
            heatsink: None,
        },
        Proposal {
            badge: ("◎ 열차폐·막냉각(TBC) 강화", "◎ Enhanced TBC / Film Cool"),
            what_ko: format!("외부 고온가스 유효 h={h2:.0} W/m²K 저감"),
            what_en: format!("Film-cooled gas h={h2:.0} W/m²K"),
            scene: sc2,
            heatsink: None,
        },
        Proposal {
            badge: ("⚡ 복합 고수명 터빈 냉각안", "⚡ Combined High-Life Blade"),
            what_ko: "블리드 -60°C + 막냉각 복합 적용".into(),
            what_en: "Bleed -60°C + film cooling".into(),
            scene: sc3,
            heatsink: None,
        },
    ])
}

/// Bisection for the smallest convection coefficient that meets the goal on the user's own bodies.
fn assembly_proposals(
    req: &AutoTuneRequest,
    cancel: &AtomicBool,
    progress: &dyn Fn(u8),
) -> Result<Vec<Proposal>, String> {
    let mut lo_h = 8.5_f64;
    let mut hi_h = 2400.0_f64;
    for i in 0..8 {
        progress((8 * i) as u8);
        let mid = (lo_h * hi_h).sqrt();
        let mut test = req.scene.clone();
        set_convection(&mut test, mid);
        if steady_peak_c(&test, cancel)? > req.goal_c {
            lo_h = mid;
        } else {
            hi_h = mid;
        }
    }
    let req_h = hi_h;
    let mut sc1 = req.scene.clone();
    set_convection(&mut sc1, req_h);

    let mut sc2 = req.scene.clone();
    let rc = &mut sc2.default_contact_resistance_m2_k_w;
    *rc = rc.min(15e-6);
    upgrade_sink_to_copper(&mut sc2, true);
    sc2.h_conv_w_m2_k = sc2.h_conv_w_m2_k.max(req_h * 0.65).max(45.0);
    let h2 = sc2.h_conv_w_m2_k;

    let mut sc3 = req.scene.clone();
    let rc = &mut sc3.default_contact_resistance_m2_k_w;
    *rc = rc.min(25e-6);
    sc3.h_conv_w_m2_k = (req_h * 1.8).clamp(135.0, 2400.0);
    if sc3.cfd.enabled {
        sc3.cfd.inlet_velocity_m_s = sc3.cfd.inlet_velocity_m_s.max(6.5);
    }
    let h3 = sc3.h_conv_w_m2_k;
    Ok(vec![
        Proposal {
            badge: ("★ 🌀 최소 필요 냉각안", "★ 🌀 Min Required Cooling"),
            what_ko: format!("대류 h = {req_h:.0} W/m²K 적용"),
            what_en: format!("Set h = {req_h:.0} W/m²K"),
            scene: sc1,
            heatsink: None,
        },
        Proposal {
            badge: ("⚙ TIM·구리 전도 개선안", "⚙ TIM + Copper Upgrade"),
            what_ko: format!("구리 방열부 + 고성능 TIM(15) + h={h2:.0}"),
            what_en: format!("Copper sink + TIM(15) + h={h2:.0}"),
            scene: sc2,
            heatsink: None,
        },
        Proposal {
            badge: ("❄ 최대 안전여유 냉각안", "❄ Max Safety Margin"),
            what_ko: format!("고강도 냉각 h = {h3:.0} W/m²K"),
            what_en: format!("High-margin h = {h3:.0} W/m²K"),
            scene: sc3,
            heatsink: None,
        },
    ])
}

/// One-click remedies offered under a MARGINAL / FAIL verdict.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum CoolingFix {
    ColderBleed,
    FilmCooling,
    MoreAirflow { h: f64 },
    WaterCooling,
    CopperSink,
    BiggerFins { count: usize, height_mm: f64 },
    BetterTim,
}

impl CoolingFix {
    /// Remedies that would actually change `scene`.
    pub fn applicable(scene: &ThermalScene3D, heatsink: Option<&HeatsinkParams>) -> Vec<Self> {
        if is_internally_cooled_hot_part(scene) {
            return vec![Self::ColderBleed, Self::FilmCooling];
        }
        let mut out = Vec::new();
        let h = scene.h_conv_w_m2_k;
        if h < 120.0 {
            let next = if h < 25.0 {
                52.0
            } else if h < 75.0 {
                115.0
            } else {
                220.0
            };
            out.push(Self::MoreAirflow { h: next });
        } else if h < 1200.0 {
            out.push(Self::WaterCooling);
        }
        if scene.bodies.iter().any(|b| is_replaceable_sink(b, false)) {
            out.push(Self::CopperSink);
        }
        if let Some(hp) = heatsink {
            let height_mm = (hp.fin_height_m * 1e3 + 14.0)
                .min(60.0)
                .max(hp.fin_height_m * 1e3);
            let count = (hp.fin_count + 4).min(24).max(hp.fin_count);
            if hp.fin_height_m < 0.050 || hp.fin_count < 20 {
                out.push(Self::BiggerFins { count, height_mm });
            }
        }
        if scene.default_contact_resistance_m2_k_w > 35e-6 {
            out.push(Self::BetterTim);
        }
        out
    }

    pub fn apply(self, scene: &mut ThermalScene3D, heatsink: Option<&mut HeatsinkParams>) {
        match self {
            Self::ColderBleed => {
                for b in &mut scene.bodies {
                    if let Some(tf) = b.fixed_temperature_k {
                        b.fixed_temperature_k = Some((tf - 55.0).max(423.15));
                    }
                }
            }
            Self::FilmCooling => scene.h_conv_w_m2_k = (scene.h_conv_w_m2_k * 0.75).max(150.0),
            Self::MoreAirflow { h } => {
                scene.h_conv_w_m2_k = h;
                if scene.cfd.enabled {
                    scene.cfd.inlet_velocity_m_s =
                        (scene.cfd.inlet_velocity_m_s * 1.85).clamp(2.5, 9.5);
                }
            }
            Self::WaterCooling => {
                scene.h_conv_w_m2_k = 1850.0;
                if scene.cfd.enabled {
                    scene.cfd.fluid = FluidKind::Water;
                    scene.cfd.inlet_velocity_m_s = 1.2;
                }
            }
            Self::CopperSink => {
                upgrade_sink_to_copper(scene, false);
                if let Some(hp) = heatsink {
                    hp.material = SolidMaterialId::CopperC10200;
                }
            }
            Self::BiggerFins { count, height_mm } => {
                if let Some(hp) = heatsink {
                    hp.fin_count = count;
                    hp.fin_height_m = height_mm * 1e-3;
                    *scene = rebuild_heatsink_scene(scene, hp);
                }
            }
            Self::BetterTim => scene.default_contact_resistance_m2_k_w = 20e-6,
        }
    }

    pub fn label(self, ko: bool) -> String {
        let s = |k: &str, e: &str| if ko { k.to_string() } else { e.to_string() };
        match self {
            Self::ColderBleed => s(
                "❄ 내부 블리드 냉각 공기 -55°C 강화",
                "❄ Boost Internal Bleed Cooling -55°C",
            ),
            Self::FilmCooling => s(
                "◎ 막냉각·열차폐(TBC) 강화 h×0.75",
                "◎ Enhance Film/TBC Shield h×0.75",
            ),
            Self::MoreAirflow { h } => s(
                &format!("🌀 냉각 풍량 상향 h→{h:.0}"),
                &format!("🌀 Boost Airflow h→{h:.0}"),
            ),
            Self::WaterCooling => s("❄ 수냉 워터블록 전환", "❄ Switch to Water Cooling"),
            Self::CopperSink => s("⚙ 방열부 구리(Cu) 변경", "⚙ Upgrade Sink to Copper"),
            Self::BiggerFins { count, height_mm } => s(
                &format!("▲ 핀 {count}개·{height_mm:.0}mm 확대"),
                &format!("▲ Expand Fins {count}×{height_mm:.0}mm"),
            ),
            Self::BetterTim => s("● 고성능 서멀구리스 적용", "● Apply High-Grade TIM"),
        }
    }

    /// Change of the peak temperature [K] (negative = cooler), from two steady solves.
    pub fn estimate_delta_c(
        self,
        scene: &ThermalScene3D,
        heatsink: Option<&HeatsinkParams>,
        baseline_c: f64,
        cancel: &AtomicBool,
    ) -> Result<f64, String> {
        let mut sc = scene.clone();
        let mut hp = heatsink.cloned();
        self.apply(&mut sc, hp.as_mut());
        Ok(steady_peak_c(&sc, cancel)? - baseline_c)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use kthermo_core::mesh3d::ThermalPreset3D;

    fn run(req: &AutoTuneRequest) -> AutoTuneOutcome {
        propose_designs(req, &AtomicBool::new(false), &|_| {}).expect("candidates")
    }

    #[test]
    fn turbine_goal_above_600c_is_honoured() {
        let scene = ThermalScene3D::from_preset(ThermalPreset3D::JetEngineTurbineBlade);
        let out = run(&AutoTuneRequest {
            scene,
            heatsink: None,
            pareto_cfg: ParetoOptConfig::default(),
            goal_c: 1120.0,
        });
        let first = &out.candidates[0];
        assert!(first.meets_goal, "{}", first.summary_en);
        // The warmest coolant that still meets the goal, not an over-cooled 600 °C design.
        assert!(
            first.t_max_c > 1000.0,
            "goal 1120 °C was tuned to {:.0} °C",
            first.t_max_c
        );
    }

    #[test]
    fn heatsink_candidates_keep_the_users_environment() {
        let hp = HeatsinkParams::default();
        let mut scene = ThermalScene3D::from_heatsink(&hp);
        scene.t_ambient_k = 273.15 + 45.0;
        scene.default_contact_resistance_m2_k_w = 40e-6;
        scene.bodies[0].heat_power_w = 120.0;
        let out = run(&AutoTuneRequest {
            scene,
            heatsink: Some(hp),
            pareto_cfg: ParetoOptConfig::default(),
            goal_c: 85.0,
        });
        for c in &out.candidates {
            assert!((c.scene.t_ambient_k - 318.15).abs() < 1e-9);
            assert!((c.scene.default_contact_resistance_m2_k_w - 40e-6).abs() < 1e-12);
            assert!((c.scene.bodies[0].heat_power_w - 120.0).abs() < 1e-9);
        }
    }

    #[test]
    fn an_unreachable_goal_is_reported_as_missed() {
        let scene = ThermalScene3D::from_preset(ThermalPreset3D::MultiChipPcb);
        let ambient_c = scene.t_ambient_k - 273.15;
        let out = run(&AutoTuneRequest {
            scene,
            heatsink: None,
            pareto_cfg: ParetoOptConfig::default(),
            goal_c: ambient_c - 5.0,
        });
        assert!(out.candidates.iter().all(|c| !c.meets_goal));
        assert!(out.candidates[0].summary_ko.contains("목표 미달"));
    }

    #[test]
    fn fix_estimates_match_a_fresh_solve_of_the_changed_scene() {
        let hp = HeatsinkParams::default();
        let mut scene = ThermalScene3D::from_heatsink(&hp);
        scene.h_conv_w_m2_k = 20.0;
        scene.default_contact_resistance_m2_k_w = 200e-6;
        let cancel = AtomicBool::new(false);
        let base = steady_peak_c(&scene, &cancel).unwrap();
        let fixes = CoolingFix::applicable(&scene, Some(&hp));
        assert!(fixes.contains(&CoolingFix::MoreAirflow { h: 52.0 }));
        assert!(fixes.contains(&CoolingFix::BetterTim));
        for fix in fixes {
            let d = fix
                .estimate_delta_c(&scene, Some(&hp), base, &cancel)
                .unwrap();
            assert!(d < 0.0, "{fix:?} predicted {d:+.2} K");
            let mut sc = scene.clone();
            let mut hp2 = hp.clone();
            fix.apply(&mut sc, Some(&mut hp2));
            let after = steady_peak_c(&sc, &cancel).unwrap();
            assert!((after - base - d).abs() < 1e-6);
        }
    }

    #[test]
    fn every_preset_keeps_its_heat_on_the_quick_grid() {
        for p in ThermalPreset3D::ALL {
            let sc = quick_scene(&ThermalScene3D::from_preset(p));
            let sol = kthermo_core::solver3d::solve_thermal_3d(&sc).unwrap();
            assert_eq!(lost_heat_w(&sc, &sol), None, "{p:?}");
        }
    }

    #[test]
    fn a_source_thinner_than_the_grid_is_noticed() {
        let mut sc = ThermalScene3D::from_heatsink(&HeatsinkParams::default());
        sc.grid_resolution = 14;
        let sol = kthermo_core::solver3d::solve_thermal_3d(&sc).unwrap();
        // Whatever the solver does with a sub-cell die, a result that lost the load is flagged.
        let lost = sol.total_heat_in_w < 0.95 * sc.bodies[0].heat_power_w;
        assert_eq!(lost_heat_w(&sc, &sol).is_some(), lost);
    }

    #[test]
    fn changing_fins_keeps_boundary_conditions_and_materials() {
        let hp = HeatsinkParams::default();
        let mut scene = ThermalScene3D::from_heatsink(&hp);
        scene.t_ambient_k = 300.0;
        scene.enable_radiation = false;
        scene.transient_duration_s = 60.0;
        scene.criteria.target_max_temp_c = Some(66.0);
        scene.bodies[1].material = SolidMaterialId::CopperC10200;
        let next = rebuild_heatsink_scene(
            &scene,
            &HeatsinkParams {
                fin_count: hp.fin_count + 3,
                ..hp.clone()
            },
        );
        assert_eq!(next.bodies.len(), scene.bodies.len() + 3);
        assert_eq!(next.t_ambient_k, 300.0);
        assert!(!next.enable_radiation);
        assert_eq!(next.transient_duration_s, 60.0);
        assert_eq!(next.criteria.target_max_temp_c, Some(66.0));
        assert_eq!(next.bodies[1].material, SolidMaterialId::CopperC10200);
    }
}
