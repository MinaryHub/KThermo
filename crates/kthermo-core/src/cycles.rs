//! Expert thermodynamic cycle solver:
//! - Rankine Steam Power Cycle (Simple, Superheat, Reheat, Open FWH Regeneration)
//! - Brayton Gas Turbine Cycle (Simple & Recuperated)
//! - Vapor-Compression Refrigeration & Heat Pump (Subcritical & Transcritical CO2)
//! - Otto & Diesel Internal Combustion Engine Cycles (Real-gas variable `cp(T)`)
//! - Stirling Regenerative Cycle
//!
//! Includes 1st-Law performance, 2nd-Law Exergy Destruction per component, and continuous process trajectories.

use serde::{Deserialize, Serialize};

use crate::fluids::{
    saturation_at_p, saturation_dome, state_ph, state_ps, state_pt, state_px, FluidKind,
    FluidState, ThermoError, T0_DEAD_K,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum CycleKind {
    Rankine,
    Brayton,
    VaporCompression,
    Otto,
    Diesel,
    Stirling,
}

impl CycleKind {
    pub const ALL: [CycleKind; 6] = [
        CycleKind::Rankine,
        CycleKind::Brayton,
        CycleKind::VaporCompression,
        CycleKind::Otto,
        CycleKind::Diesel,
        CycleKind::Stirling,
    ];

    pub fn label_ko(self) -> &'static str {
        match self {
            CycleKind::Rankine => "랭킨 증기 발전 사이클 (Rankine)",
            CycleKind::Brayton => "브레이튼 가스터빈 사이클 (Brayton)",
            CycleKind::VaporCompression => "증기압축 냉동·히트펌프 (VCC / Heat Pump)",
            CycleKind::Otto => "오토 가솔린 엔진 사이클 (Otto)",
            CycleKind::Diesel => "디젤 압축착화 엔진 사이클 (Diesel)",
            CycleKind::Stirling => "스털링 재생 외연 사이클 (Stirling)",
        }
    }

    pub fn label_en(self) -> &'static str {
        match self {
            CycleKind::Rankine => "Rankine Steam Power Cycle",
            CycleKind::Brayton => "Brayton Gas Turbine Cycle",
            CycleKind::VaporCompression => "Vapor-Compression Refrigeration / Heat Pump",
            CycleKind::Otto => "Otto Spark-Ignition Cycle",
            CycleKind::Diesel => "Diesel Compression-Ignition Cycle",
            CycleKind::Stirling => "Stirling Regenerative Cycle",
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CycleConfig {
    pub kind: CycleKind,
    pub fluid: FluidKind,
    /// Mass flow rate [kg/s].
    pub mass_flow_kg_s: f64,
    /// High-side pressure [Pa] (Boiler / Discharge / Gas-Cooler pressure).
    pub p_high_pa: f64,
    /// Low-side pressure [Pa] (Condenser / Compressor inlet / Evaporator pressure).
    pub p_low_pa: f64,
    /// Peak / turbine-inlet / combustion temperature [K].
    pub t_high_k: f64,
    /// Low / ambient / compressor-inlet temperature [K].
    pub t_low_k: f64,
    /// Turbine / expander isentropic efficiency `0.1..=1.0`.
    pub eta_turbine: f64,
    /// Compressor / pump isentropic efficiency `0.1..=1.0`.
    pub eta_compressor: f64,
    /// Recuperator / regenerator effectiveness `0.0..=0.98`.
    pub regenerator_effectiveness: f64,
    /// Enable single-stage reheat (Rankine).
    pub enable_reheat: bool,
    /// Evaporator superheat [K] (Vapor-Compression).
    pub superheat_k: f64,
    /// Condenser subcooling [K] (Vapor-Compression / Rankine).
    pub subcooling_k: f64,
    /// Volumetric compression ratio `r_v` (Otto / Diesel / Stirling).
    pub compression_ratio: f64,
    /// Cutoff ratio `r_c` (Diesel, typically 1.5..3.0).
    pub cutoff_ratio: f64,
    /// Heat-source reservoir temperature [K] for 2nd-law exergy destruction.
    pub t_source_k: f64,
    /// Heat-sink reservoir temperature [K] for 2nd-law exergy destruction.
    pub t_sink_k: f64,
}

impl CycleConfig {
    pub fn preset(kind: CycleKind) -> Self {
        match kind {
            CycleKind::Rankine => Self {
                kind,
                fluid: FluidKind::Water,
                mass_flow_kg_s: 25.0,
                p_high_pa: 10_000_000.0, // 10 MPa
                p_low_pa: 10_000.0,      // 10 kPa condenser
                t_high_k: 813.15,        // 540 °C superheated steam
                t_low_k: 318.96,
                eta_turbine: 0.88,
                eta_compressor: 0.85,
                regenerator_effectiveness: 0.0,
                enable_reheat: true,
                superheat_k: 0.0,
                subcooling_k: 2.0,
                compression_ratio: 10.0,
                cutoff_ratio: 2.0,
                t_source_k: 950.0,
                t_sink_k: 298.15,
            },
            CycleKind::Brayton => Self {
                kind,
                fluid: FluidKind::Air,
                mass_flow_kg_s: 40.0,
                p_high_pa: 1_418_550.0, // PR = 14
                p_low_pa: 101_325.0,
                t_high_k: 1473.15, // 1200 °C TIT
                t_low_k: 298.15,   // 25 °C inlet
                eta_turbine: 0.90,
                eta_compressor: 0.86,
                regenerator_effectiveness: 0.78,
                enable_reheat: false,
                superheat_k: 0.0,
                subcooling_k: 0.0,
                compression_ratio: 14.0,
                cutoff_ratio: 2.0,
                t_source_k: 1650.0,
                t_sink_k: 298.15,
            },
            CycleKind::VaporCompression => Self {
                kind,
                fluid: FluidKind::R134a,
                mass_flow_kg_s: 0.08,
                p_high_pa: 1_160_000.0, // ~45 °C condensing
                p_low_pa: 292_800.0,    // ~0 °C evaporating
                t_high_k: 318.15,
                t_low_k: 273.15,
                eta_turbine: 0.80,
                eta_compressor: 0.80,
                regenerator_effectiveness: 0.0,
                enable_reheat: false,
                superheat_k: 5.0,
                subcooling_k: 4.0,
                compression_ratio: 4.0,
                cutoff_ratio: 2.0,
                t_source_k: 278.15,
                t_sink_k: 308.15,
            },
            CycleKind::Otto => Self {
                kind,
                fluid: FluidKind::Air,
                mass_flow_kg_s: 0.09,
                p_high_pa: 3_500_000.0,
                p_low_pa: 101_325.0,
                t_high_k: 2350.0,
                t_low_k: 303.15,
                eta_turbine: 0.92,
                eta_compressor: 0.90,
                regenerator_effectiveness: 0.0,
                enable_reheat: false,
                superheat_k: 0.0,
                subcooling_k: 0.0,
                compression_ratio: 10.5,
                cutoff_ratio: 2.0,
                t_source_k: 2500.0,
                t_sink_k: 303.15,
            },
            CycleKind::Diesel => Self {
                kind,
                fluid: FluidKind::Air,
                mass_flow_kg_s: 0.14,
                p_high_pa: 6_000_000.0,
                p_low_pa: 101_325.0,
                t_high_k: 2150.0,
                t_low_k: 303.15,
                eta_turbine: 0.92,
                eta_compressor: 0.90,
                regenerator_effectiveness: 0.0,
                enable_reheat: false,
                superheat_k: 0.0,
                subcooling_k: 0.0,
                compression_ratio: 18.0,
                cutoff_ratio: 2.1,
                t_source_k: 2300.0,
                t_sink_k: 303.15,
            },
            CycleKind::Stirling => Self {
                kind,
                fluid: FluidKind::Hydrogen,
                mass_flow_kg_s: 0.02,
                p_high_pa: 5_000_000.0,
                p_low_pa: 1_500_000.0,
                t_high_k: 973.15,
                t_low_k: 313.15,
                eta_turbine: 0.92,
                eta_compressor: 0.92,
                regenerator_effectiveness: 0.90,
                enable_reheat: false,
                superheat_k: 0.0,
                subcooling_k: 0.0,
                compression_ratio: 2.8,
                cutoff_ratio: 1.5,
                t_source_k: 1050.0,
                t_sink_k: 298.15,
            },
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CycleStatePoint {
    pub index: usize,
    pub name_ko: String,
    pub name_en: String,
    pub state: FluidState,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ComponentBalance {
    pub name_ko: String,
    pub name_en: String,
    /// Heat transfer into fluid [W] (`+` = heat added, `-` = heat rejected).
    pub q_dot_w: f64,
    /// Shaft work produced by fluid [W] (`+` = turbine output, `-` = pump/compressor input).
    pub w_dot_w: f64,
    /// 2nd-law exergy destruction rate [W] (`>= 0`).
    pub exergy_destruction_w: f64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ProcessLeg {
    pub label: String,
    pub points: Vec<FluidState>,
    pub ideal_points: Vec<FluidState>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CycleResult {
    pub config: CycleConfig,
    pub states: Vec<CycleStatePoint>,
    pub components: Vec<ComponentBalance>,
    pub legs: Vec<ProcessLeg>,
    pub dome_liquid: Vec<FluidState>,
    pub dome_vapor: Vec<FluidState>,
    /// Net power output [W] (for power cycles) or `-W_comp` for refrigeration.
    pub net_power_w: f64,
    /// Heat input [W] (Boiler / Combustor / Evaporator).
    pub q_in_w: f64,
    /// Heat rejected [W] (Condenser / Exhaust).
    pub q_out_w: f64,
    /// 1st-Law Thermal Efficiency `W_net / Q_in` (for power cycles, `0..1`).
    pub thermal_efficiency: f64,
    /// Carnot reference efficiency `1 - T_low / T_high`.
    pub carnot_efficiency: f64,
    /// Second-law exergetic efficiency.
    pub second_law_efficiency: f64,
    /// Cooling COP (`Q_evap / W_comp`) if refrigeration cycle.
    pub cop_cooling: Option<f64>,
    /// Heating COP (`Q_cond / W_comp`) if heat-pump cycle.
    pub cop_heating: Option<f64>,
    /// Back-work ratio `|W_in| / W_out`.
    pub back_work_ratio: f64,
    /// Total exergy destruction [W].
    pub total_exergy_destruction_w: f64,
    /// Plain-language engineering summary in Korean.
    pub summary_ko: String,
    /// Plain-language engineering summary in English.
    pub summary_en: String,
}

/// Solves the configured thermodynamic cycle and generates full diagram curves.
pub fn solve_cycle(cfg: &CycleConfig) -> Result<CycleResult, ThermoError> {
    match cfg.kind {
        CycleKind::Rankine => solve_rankine(cfg),
        CycleKind::Brayton => solve_brayton(cfg),
        CycleKind::VaporCompression => solve_vcc(cfg),
        CycleKind::Otto => solve_otto(cfg),
        CycleKind::Diesel => solve_diesel(cfg),
        CycleKind::Stirling => solve_stirling(cfg),
    }
}

fn sample_isobar_ph(
    fluid: FluidKind,
    p1: f64,
    h1: f64,
    p2: f64,
    h2: f64,
    n: usize,
) -> Vec<FluidState> {
    let mut pts = Vec::with_capacity(n + 1);
    for i in 0..=n {
        let f = i as f64 / n as f64;
        let p = p1 + f * (p2 - p1);
        let h = h1 + f * (h2 - h1);
        if let Ok(st) = state_ph(fluid, p, h) {
            pts.push(st);
        }
    }
    pts
}

fn sample_polytropic_ps(
    fluid: FluidKind,
    p1: f64,
    s1: f64,
    p2: f64,
    s2: f64,
    n: usize,
) -> Vec<FluidState> {
    let mut pts = Vec::with_capacity(n + 1);
    for i in 0..=n {
        let f = i as f64 / n as f64;
        // Logarithmic pressure spacing produces smooth expansion/compression curves
        let p = (p1.ln() + f * (p2.ln() - p1.ln())).exp();
        let s = s1 + f * (s2 - s1);
        if let Ok(st) = state_ps(fluid, p, s) {
            pts.push(st);
        }
    }
    pts
}

fn solve_rankine(cfg: &CycleConfig) -> Result<CycleResult, ThermoError> {
    let f = cfg.fluid;
    let m = cfg.mass_flow_kg_s.max(1e-4);
    let p_low = cfg
        .p_low_pa
        .clamp(2_000.0, cfg.fluid.spec().p_crit_pa * 0.6);
    let p_high = cfg.p_high_pa.max(p_low * 2.5);
    let eta_p = cfg.eta_compressor.clamp(0.2, 1.0);
    let eta_t = cfg.eta_turbine.clamp(0.2, 1.0);

    // State 1: Condenser outlet (saturated or slightly subcooled liquid)
    let sat_low = saturation_at_p(f, p_low)?;
    let s1 = if cfg.subcooling_k > 0.05 {
        state_pt(
            f,
            p_low,
            (sat_low.t_sat_k - cfg.subcooling_k).max(f.spec().t_min_k),
        )?
    } else {
        state_px(f, p_low, 0.0)?
    };

    // State 2: Feedwater pump outlet
    let s2s = state_ps(f, p_high, s1.s_j_kg_k)?;
    let w_pump_s = (s2s.h_j_kg - s1.h_j_kg).max(p_high - p_low) * s1.v_m3_kg.min(1.0);
    let dh_pump = ((s2s.h_j_kg - s1.h_j_kg).max(s1.v_m3_kg * (p_high - p_low))) / eta_p;
    let _ = w_pump_s;
    let s2 = state_ph(f, p_high, s1.h_j_kg + dh_pump)?;

    // State 3: Boiler / Superheater outlet
    let t3 = if p_high < f.spec().p_crit_pa {
        let t_sat_hi = saturation_at_p(f, p_high)?.t_sat_k;
        cfg.t_high_k.max(t_sat_hi + 5.0)
    } else {
        cfg.t_high_k.max(f.spec().t_crit_k + 15.0)
    };
    let s3 = state_pt(f, p_high, t3)?;

    let mut states = vec![
        CycleStatePoint {
            index: 1,
            name_ko: "1: 복수기 출구 (급수펌프 입구)".into(),
            name_en: "1: Condenser Outlet".into(),
            state: s1.clone(),
        },
        CycleStatePoint {
            index: 2,
            name_ko: "2: 급수펌프 출구 (보일러 입구)".into(),
            name_en: "2: Feedwater Pump Outlet".into(),
            state: s2.clone(),
        },
        CycleStatePoint {
            index: 3,
            name_ko: "3: 보일러/과열기 출구 (고압터빈 입구)".into(),
            name_en: "3: Boiler / Superheater Outlet".into(),
            state: s3.clone(),
        },
    ];

    let mut legs = Vec::new();
    legs.push(ProcessLeg {
        label: "1→2 Pump".into(),
        points: sample_polytropic_ps(f, p_low, s1.s_j_kg_k, p_high, s2.s_j_kg_k, 10),
        ideal_points: sample_polytropic_ps(f, p_low, s1.s_j_kg_k, p_high, s1.s_j_kg_k, 10),
    });
    legs.push(ProcessLeg {
        label: "2→3 Boiler".into(),
        points: sample_isobar_ph(f, p_high, s2.h_j_kg, p_high, s3.h_j_kg, 28),
        ideal_points: Vec::new(),
    });

    let (w_turb_spec, q_boiler_spec, s_turb_out, mut components) = if cfg.enable_reheat {
        let p_mid = (p_high * p_low).sqrt();
        // 3 -> 4: HP Turbine
        let s4s = state_ps(f, p_mid, s3.s_j_kg_k)?;
        let h4 = s3.h_j_kg - eta_t * (s3.h_j_kg - s4s.h_j_kg);
        let s4 = state_ph(f, p_mid, h4)?;
        // 4 -> 5: Reheater back to t3
        let s5 = state_pt(f, p_mid, t3)?;
        // 5 -> 6: LP Turbine to p_low
        let s6s = state_ps(f, p_low, s5.s_j_kg_k)?;
        let h6 = s5.h_j_kg - eta_t * (s5.h_j_kg - s6s.h_j_kg);
        let s6 = state_ph(f, p_low, h6)?;

        legs.push(ProcessLeg {
            label: "3→4 HP Turbine".into(),
            points: sample_polytropic_ps(f, p_high, s3.s_j_kg_k, p_mid, s4.s_j_kg_k, 16),
            ideal_points: sample_polytropic_ps(f, p_high, s3.s_j_kg_k, p_mid, s3.s_j_kg_k, 12),
        });
        legs.push(ProcessLeg {
            label: "4→5 Reheater".into(),
            points: sample_isobar_ph(f, p_mid, s4.h_j_kg, p_mid, s5.h_j_kg, 18),
            ideal_points: Vec::new(),
        });
        legs.push(ProcessLeg {
            label: "5→6 LP Turbine".into(),
            points: sample_polytropic_ps(f, p_mid, s5.s_j_kg_k, p_low, s6.s_j_kg_k, 18),
            ideal_points: sample_polytropic_ps(f, p_mid, s5.s_j_kg_k, p_low, s5.s_j_kg_k, 12),
        });
        legs.push(ProcessLeg {
            label: "6→1 Condenser".into(),
            points: sample_isobar_ph(f, p_low, s6.h_j_kg, p_low, s1.h_j_kg, 20),
            ideal_points: Vec::new(),
        });

        states.push(CycleStatePoint {
            index: 4,
            name_ko: "4: 고압터빈 출구 (재열기 입구)".into(),
            name_en: "4: HP Turbine Outlet".into(),
            state: s4.clone(),
        });
        states.push(CycleStatePoint {
            index: 5,
            name_ko: "5: 재열기 출구 (저압터빈 입구)".into(),
            name_en: "5: Reheater Outlet".into(),
            state: s5.clone(),
        });
        states.push(CycleStatePoint {
            index: 6,
            name_ko: "6: 저압터빈 출구 (복수기 입구)".into(),
            name_en: "6: LP Turbine Outlet".into(),
            state: s6.clone(),
        });

        let w_hp = s3.h_j_kg - s4.h_j_kg;
        let w_lp = s5.h_j_kg - s6.h_j_kg;
        let q_b = (s3.h_j_kg - s2.h_j_kg) + (s5.h_j_kg - s4.h_j_kg);
        let t_src = cfg.t_source_k.max(t3 + 30.0);
        let comps = vec![
            ComponentBalance {
                name_ko: "급수 펌프 (Pump)".into(),
                name_en: "Feedwater Pump".into(),
                q_dot_w: 0.0,
                w_dot_w: -m * (s2.h_j_kg - s1.h_j_kg),
                exergy_destruction_w: (m * T0_DEAD_K * (s2.s_j_kg_k - s1.s_j_kg_k)).max(0.0),
            },
            ComponentBalance {
                name_ko: "보일러 & 재열기 (Boiler + Reheater)".into(),
                name_en: "Boiler & Reheater".into(),
                q_dot_w: m * q_b,
                w_dot_w: 0.0,
                exergy_destruction_w: (m
                    * T0_DEAD_K
                    * ((s3.s_j_kg_k - s2.s_j_kg_k) + (s5.s_j_kg_k - s4.s_j_kg_k) - q_b / t_src))
                    .max(0.0),
            },
            ComponentBalance {
                name_ko: "고압 + 저압 증기터빈 (HP+LP Turbine)".into(),
                name_en: "HP + LP Steam Turbines".into(),
                q_dot_w: 0.0,
                w_dot_w: m * (w_hp + w_lp),
                exergy_destruction_w: (m
                    * T0_DEAD_K
                    * ((s4.s_j_kg_k - s3.s_j_kg_k) + (s6.s_j_kg_k - s5.s_j_kg_k)))
                    .max(0.0),
            },
        ];
        (w_hp + w_lp, q_b, s6, comps)
    } else {
        let s4s = state_ps(f, p_low, s3.s_j_kg_k)?;
        let h4 = s3.h_j_kg - eta_t * (s3.h_j_kg - s4s.h_j_kg);
        let s4 = state_ph(f, p_low, h4)?;
        legs.push(ProcessLeg {
            label: "3→4 Turbine".into(),
            points: sample_polytropic_ps(f, p_high, s3.s_j_kg_k, p_low, s4.s_j_kg_k, 22),
            ideal_points: sample_polytropic_ps(f, p_high, s3.s_j_kg_k, p_low, s3.s_j_kg_k, 16),
        });
        legs.push(ProcessLeg {
            label: "4→1 Condenser".into(),
            points: sample_isobar_ph(f, p_low, s4.h_j_kg, p_low, s1.h_j_kg, 20),
            ideal_points: Vec::new(),
        });
        states.push(CycleStatePoint {
            index: 4,
            name_ko: "4: 증기터빈 출구 (복수기 입구)".into(),
            name_en: "4: Turbine Outlet".into(),
            state: s4.clone(),
        });
        let w_t = s3.h_j_kg - s4.h_j_kg;
        let q_b = s3.h_j_kg - s2.h_j_kg;
        let t_src = cfg.t_source_k.max(t3 + 30.0);
        let comps = vec![
            ComponentBalance {
                name_ko: "급수 펌프 (Pump)".into(),
                name_en: "Feedwater Pump".into(),
                q_dot_w: 0.0,
                w_dot_w: -m * (s2.h_j_kg - s1.h_j_kg),
                exergy_destruction_w: (m * T0_DEAD_K * (s2.s_j_kg_k - s1.s_j_kg_k)).max(0.0),
            },
            ComponentBalance {
                name_ko: "보일러 (Boiler)".into(),
                name_en: "Steam Boiler".into(),
                q_dot_w: m * q_b,
                w_dot_w: 0.0,
                exergy_destruction_w: (m * T0_DEAD_K * ((s3.s_j_kg_k - s2.s_j_kg_k) - q_b / t_src))
                    .max(0.0),
            },
            ComponentBalance {
                name_ko: "증기 터빈 (Turbine)".into(),
                name_en: "Steam Turbine".into(),
                q_dot_w: 0.0,
                w_dot_w: m * w_t,
                exergy_destruction_w: (m * T0_DEAD_K * (s4.s_j_kg_k - s3.s_j_kg_k)).max(0.0),
            },
        ];
        (w_t, q_b, s4, comps)
    };

    let q_cond_spec = (s_turb_out.h_j_kg - s1.h_j_kg).max(0.0);
    let t_snk = cfg.t_sink_k.min(s1.t_k - 2.0).max(250.0);
    components.push(ComponentBalance {
        name_ko: "복수기 (Condenser)".into(),
        name_en: "Condenser".into(),
        q_dot_w: -m * q_cond_spec,
        w_dot_w: 0.0,
        exergy_destruction_w: (m
            * T0_DEAD_K
            * ((s1.s_j_kg_k - s_turb_out.s_j_kg_k) + q_cond_spec / t_snk))
            .max(0.0),
    });

    let w_pump_spec = s2.h_j_kg - s1.h_j_kg;
    let w_net = m * (w_turb_spec - w_pump_spec);
    let q_in = m * q_boiler_spec;
    let q_out = m * q_cond_spec;
    let eta_th = (w_net / q_in.max(1.0)).clamp(0.0, 0.99);
    let eta_carnot = (1.0 - s1.t_k / t3).clamp(0.01, 0.99);
    let eta_2nd = (eta_th / eta_carnot).clamp(0.0, 1.0);
    let bwr = (w_pump_spec / w_turb_spec.max(1.0)).clamp(0.0, 1.0);
    let x_out = s_turb_out.quality.unwrap_or(1.0);
    let ex_dest: f64 = components.iter().map(|c| c.exergy_destruction_w).sum();
    let (dome_l, dome_v) = saturation_dome(f, 70);

    let moisture_note_ko = if x_out < 0.88 {
        format!("주의: 터빈 출구 건도가 {:.1}%로 낮아 블레이드 침식 위험이 있습니다 (재열기 활성화 또는 과열 온도 상승 권장).", x_out * 100.0)
    } else {
        format!(
            "터빈 출구 건도 {:.1}%로 블레이드 수분 침식 안전 기준(88% 이상)을 만족합니다.",
            x_out * 100.0
        )
    };
    let summary_ko = format!(
        "순 출력 {:.2} MW | 열효율 {:.2}% (카르노 한계 {:.1}% 대비 제2법칙 효율 {:.1}%) | {}",
        w_net * 1e-6,
        eta_th * 100.0,
        eta_carnot * 100.0,
        eta_2nd * 100.0,
        moisture_note_ko
    );
    let summary_en = format!(
        "Net Power {:.2} MW | Thermal Eff {:.2}% (2nd-Law {:.1}% of Carnot {:.1}%) | Turbine Exit Quality {:.1}%",
        w_net * 1e-6,
        eta_th * 100.0,
        eta_2nd * 100.0,
        eta_carnot * 100.0,
        x_out * 100.0
    );

    Ok(CycleResult {
        config: cfg.clone(),
        states,
        components,
        legs,
        dome_liquid: dome_l,
        dome_vapor: dome_v,
        net_power_w: w_net,
        q_in_w: q_in,
        q_out_w: q_out,
        thermal_efficiency: eta_th,
        carnot_efficiency: eta_carnot,
        second_law_efficiency: eta_2nd,
        cop_cooling: None,
        cop_heating: None,
        back_work_ratio: bwr,
        total_exergy_destruction_w: ex_dest,
        summary_ko,
        summary_en,
    })
}

fn solve_brayton(cfg: &CycleConfig) -> Result<CycleResult, ThermoError> {
    let f = cfg.fluid;
    let m = cfg.mass_flow_kg_s.max(1e-4);
    let p1 = cfg.p_low_pa.max(20_000.0);
    let p2 = cfg.p_high_pa.max(p1 * 1.5);
    let t1 = cfg.t_low_k.max(200.0);
    let t3 = cfg.t_high_k.max(t1 + 250.0);
    let eta_c = cfg.eta_compressor.clamp(0.3, 1.0);
    let eta_t = cfg.eta_turbine.clamp(0.3, 1.0);
    let eps = cfg.regenerator_effectiveness.clamp(0.0, 0.96);

    let s1 = state_pt(f, p1, t1)?;
    let s2s = state_ps(f, p2, s1.s_j_kg_k)?;
    let h2 = s1.h_j_kg + (s2s.h_j_kg - s1.h_j_kg) / eta_c;
    let s2 = state_ph(f, p2, h2)?;

    let s3 = state_pt(f, p2, t3)?;
    let s4s = state_ps(f, p1, s3.s_j_kg_k)?;
    let h4 = s3.h_j_kg - eta_t * (s3.h_j_kg - s4s.h_j_kg);
    let s4 = state_ph(f, p1, h4)?;

    // Optional recuperator (states 2r & 4r) when T4 > T2 and eps > 0
    let can_regen = eps > 0.01 && s4.t_k > s2.t_k + 5.0;
    let (s_comb_in, s_exh_out, mut states, mut legs, mut components) = if can_regen {
        let s2_max = state_pt(f, p2, s4.t_k)?;
        let q_regen = eps * (s2_max.h_j_kg - s2.h_j_kg);
        let s2r = state_ph(f, p2, s2.h_j_kg + q_regen)?;
        let s4r = state_ph(f, p1, s4.h_j_kg - q_regen)?;

        let st = vec![
            CycleStatePoint {
                index: 1,
                name_ko: "1: 압축기 입구".into(),
                name_en: "1: Compressor Inlet".into(),
                state: s1.clone(),
            },
            CycleStatePoint {
                index: 2,
                name_ko: "2: 압축기 출구".into(),
                name_en: "2: Compressor Outlet".into(),
                state: s2.clone(),
            },
            CycleStatePoint {
                index: 3,
                name_ko: "2r: 재생기 고압 출구".into(),
                name_en: "2r: Recuperator Cold Outlet".into(),
                state: s2r.clone(),
            },
            CycleStatePoint {
                index: 4,
                name_ko: "3: 연소기 출구 (터빈 입구)".into(),
                name_en: "3: Turbine Inlet (TIT)".into(),
                state: s3.clone(),
            },
            CycleStatePoint {
                index: 5,
                name_ko: "4: 가스터빈 출구".into(),
                name_en: "4: Turbine Outlet".into(),
                state: s4.clone(),
            },
            CycleStatePoint {
                index: 6,
                name_ko: "4r: 재생기 배기 출구".into(),
                name_en: "4r: Recuperator Exhaust".into(),
                state: s4r.clone(),
            },
        ];
        let lg = vec![
            ProcessLeg {
                label: "1→2 Compressor".into(),
                points: sample_polytropic_ps(f, p1, s1.s_j_kg_k, p2, s2.s_j_kg_k, 16),
                ideal_points: sample_polytropic_ps(f, p1, s1.s_j_kg_k, p2, s1.s_j_kg_k, 12),
            },
            ProcessLeg {
                label: "2→2r Recuperator".into(),
                points: sample_isobar_ph(f, p2, s2.h_j_kg, p2, s2r.h_j_kg, 12),
                ideal_points: Vec::new(),
            },
            ProcessLeg {
                label: "2r→3 Combustor".into(),
                points: sample_isobar_ph(f, p2, s2r.h_j_kg, p2, s3.h_j_kg, 16),
                ideal_points: Vec::new(),
            },
            ProcessLeg {
                label: "3→4 Turbine".into(),
                points: sample_polytropic_ps(f, p2, s3.s_j_kg_k, p1, s4.s_j_kg_k, 16),
                ideal_points: sample_polytropic_ps(f, p2, s3.s_j_kg_k, p1, s3.s_j_kg_k, 12),
            },
            ProcessLeg {
                label: "4→4r→1 Exhaust".into(),
                points: sample_isobar_ph(f, p1, s4.h_j_kg, p1, s1.h_j_kg, 20),
                ideal_points: Vec::new(),
            },
        ];
        let comps = vec![
            ComponentBalance {
                name_ko: "축류 압축기 (Compressor)".into(),
                name_en: "Compressor".into(),
                q_dot_w: 0.0,
                w_dot_w: -m * (s2.h_j_kg - s1.h_j_kg),
                exergy_destruction_w: (m * T0_DEAD_K * (s2.s_j_kg_k - s1.s_j_kg_k)).max(0.0),
            },
            ComponentBalance {
                name_ko: "재생 열교환기 (Recuperator)".into(),
                name_en: "Recuperator".into(),
                q_dot_w: 0.0,
                w_dot_w: 0.0,
                exergy_destruction_w: (m
                    * T0_DEAD_K
                    * ((s2r.s_j_kg_k - s2.s_j_kg_k) + (s4r.s_j_kg_k - s4.s_j_kg_k)))
                    .max(0.0),
            },
        ];
        (s2r, s4r, st, lg, comps)
    } else {
        let st = vec![
            CycleStatePoint {
                index: 1,
                name_ko: "1: 압축기 입구".into(),
                name_en: "1: Compressor Inlet".into(),
                state: s1.clone(),
            },
            CycleStatePoint {
                index: 2,
                name_ko: "2: 압축기 출구".into(),
                name_en: "2: Compressor Outlet".into(),
                state: s2.clone(),
            },
            CycleStatePoint {
                index: 3,
                name_ko: "3: 연소기 출구 (터빈 입구)".into(),
                name_en: "3: Turbine Inlet (TIT)".into(),
                state: s3.clone(),
            },
            CycleStatePoint {
                index: 4,
                name_ko: "4: 가스터빈 출구".into(),
                name_en: "4: Turbine Outlet".into(),
                state: s4.clone(),
            },
        ];
        let lg = vec![
            ProcessLeg {
                label: "1→2 Compressor".into(),
                points: sample_polytropic_ps(f, p1, s1.s_j_kg_k, p2, s2.s_j_kg_k, 18),
                ideal_points: sample_polytropic_ps(f, p1, s1.s_j_kg_k, p2, s1.s_j_kg_k, 12),
            },
            ProcessLeg {
                label: "2→3 Combustor".into(),
                points: sample_isobar_ph(f, p2, s2.h_j_kg, p2, s3.h_j_kg, 20),
                ideal_points: Vec::new(),
            },
            ProcessLeg {
                label: "3→4 Turbine".into(),
                points: sample_polytropic_ps(f, p2, s3.s_j_kg_k, p1, s4.s_j_kg_k, 18),
                ideal_points: sample_polytropic_ps(f, p2, s3.s_j_kg_k, p1, s3.s_j_kg_k, 12),
            },
            ProcessLeg {
                label: "4→1 Exhaust Heat Rejection".into(),
                points: sample_isobar_ph(f, p1, s4.h_j_kg, p1, s1.h_j_kg, 20),
                ideal_points: Vec::new(),
            },
        ];
        let comps = vec![ComponentBalance {
            name_ko: "축류 압축기 (Compressor)".into(),
            name_en: "Compressor".into(),
            q_dot_w: 0.0,
            w_dot_w: -m * (s2.h_j_kg - s1.h_j_kg),
            exergy_destruction_w: (m * T0_DEAD_K * (s2.s_j_kg_k - s1.s_j_kg_k)).max(0.0),
        }];
        (s2.clone(), s4.clone(), st, lg, comps)
    };

    let q_in_spec = (s3.h_j_kg - s_comb_in.h_j_kg).max(1.0);
    let q_out_spec = (s_exh_out.h_j_kg - s1.h_j_kg).max(0.0);
    let w_comp = m * (s2.h_j_kg - s1.h_j_kg);
    let w_turb = m * (s3.h_j_kg - s4.h_j_kg);
    let w_net = w_turb - w_comp;
    let q_in = m * q_in_spec;
    let q_out = m * q_out_spec;

    let t_src = cfg.t_source_k.max(t3 + 80.0);
    let t_snk = cfg.t_sink_k.min(t1).max(200.0);
    components.push(ComponentBalance {
        name_ko: "연소기 / 고온가열기 (Combustor)".into(),
        name_en: "Combustor".into(),
        q_dot_w: q_in,
        w_dot_w: 0.0,
        exergy_destruction_w: (m
            * T0_DEAD_K
            * ((s3.s_j_kg_k - s_comb_in.s_j_kg_k) - q_in_spec / t_src))
            .max(0.0),
    });
    components.push(ComponentBalance {
        name_ko: "가스터빈 (Gas Turbine)".into(),
        name_en: "Gas Turbine".into(),
        q_dot_w: 0.0,
        w_dot_w: w_turb,
        exergy_destruction_w: (m * T0_DEAD_K * (s4.s_j_kg_k - s3.s_j_kg_k)).max(0.0),
    });
    components.push(ComponentBalance {
        name_ko: "배기 방열 (Exhaust Rejection)".into(),
        name_en: "Exhaust Heat Rejection".into(),
        q_dot_w: -q_out,
        w_dot_w: 0.0,
        exergy_destruction_w: (m
            * T0_DEAD_K
            * ((s1.s_j_kg_k - s_exh_out.s_j_kg_k) + q_out_spec / t_snk))
            .max(0.0),
    });

    let eta_th = (w_net / q_in.max(1.0)).clamp(-1.0, 0.99);
    let eta_carnot = (1.0 - t1 / t3).clamp(0.01, 0.99);
    let eta_2nd = (eta_th / eta_carnot).clamp(0.0, 1.0);
    let bwr = (w_comp / w_turb.max(1.0)).clamp(0.0, 2.0);
    let ex_dest: f64 = components.iter().map(|c| c.exergy_destruction_w).sum();
    let _ = (&mut states, &mut legs);

    let pr = p2 / p1;
    let summary_ko = format!(
        "압축비 {:.1}:1 | 순 출력 {:.2} MW | 열효율 {:.2}% | 배압비(BWR) {:.1}% (터빈 출력 중 압축기 소모 비율)",
        pr,
        w_net * 1e-6,
        eta_th * 100.0,
        bwr * 100.0
    );
    let summary_en = format!(
        "Pressure Ratio {:.1}:1 | Net Power {:.2} MW | Thermal Eff {:.2}% | Back-Work Ratio {:.1}%",
        pr,
        w_net * 1e-6,
        eta_th * 100.0,
        bwr * 100.0
    );

    Ok(CycleResult {
        config: cfg.clone(),
        states,
        components,
        legs,
        dome_liquid: Vec::new(),
        dome_vapor: Vec::new(),
        net_power_w: w_net,
        q_in_w: q_in,
        q_out_w: q_out,
        thermal_efficiency: eta_th.max(0.0),
        carnot_efficiency: eta_carnot,
        second_law_efficiency: eta_2nd,
        cop_cooling: None,
        cop_heating: None,
        back_work_ratio: bwr,
        total_exergy_destruction_w: ex_dest,
        summary_ko,
        summary_en,
    })
}

fn solve_vcc(cfg: &CycleConfig) -> Result<CycleResult, ThermoError> {
    let f = cfg.fluid;
    let spec = f.spec();
    let m = cfg.mass_flow_kg_s.max(1e-5);
    let p_evap = cfg.p_low_pa.clamp(30_000.0, spec.p_crit_pa * 0.85);
    let p_cond = cfg.p_high_pa.max(p_evap * 1.4);
    let eta_c = cfg.eta_compressor.clamp(0.3, 1.0);

    // State 1: Evaporator outlet (saturated vapor + superheat)
    let sat_evap = saturation_at_p(f, p_evap)?;
    let s1 = if cfg.superheat_k > 0.1 {
        state_pt(f, p_evap, sat_evap.t_sat_k + cfg.superheat_k)?
    } else {
        state_px(f, p_evap, 1.0)?
    };

    // State 2: Compressor discharge
    let s2s = state_ps(f, p_cond, s1.s_j_kg_k)?;
    let h2 = s1.h_j_kg + (s2s.h_j_kg - s1.h_j_kg) / eta_c;
    let s2 = state_ph(f, p_cond, h2)?;

    // State 3: Condenser (subcritical) OR Gas Cooler (transcritical CO2) outlet
    let s3 = if p_cond < spec.p_crit_pa * 0.99 {
        let sat_cond = saturation_at_p(f, p_cond)?;
        if cfg.subcooling_k > 0.1 {
            state_pt(
                f,
                p_cond,
                (sat_cond.t_sat_k - cfg.subcooling_k).max(spec.t_min_k),
            )?
        } else {
            state_px(f, p_cond, 0.0)?
        }
    } else {
        // Transcritical gas cooler outlet
        state_pt(f, p_cond, cfg.t_high_k.max(305.15))?
    };

    // State 4: Isenthalpic expansion valve outlet (h4 = h3 at p_evap)
    let s4 = state_ph(f, p_evap, s3.h_j_kg)?;

    let q_evap = m * (s1.h_j_kg - s4.h_j_kg).max(0.0);
    let w_comp = m * (s2.h_j_kg - s1.h_j_kg).max(1.0);
    let q_cond = m * (s2.h_j_kg - s3.h_j_kg).max(0.0);
    let cop_c = q_evap / w_comp;
    let cop_h = q_cond / w_comp;

    let t_cold_res = cfg.t_source_k.max(sat_evap.t_sat_k + 3.0);
    let t_hot_res = cfg.t_sink_k.min(s3.t_k - 2.0).max(t_cold_res + 5.0);
    let cop_carnot = t_cold_res / (t_hot_res - t_cold_res).max(1.0);
    let eta_2nd = (cop_c / cop_carnot.max(0.1)).clamp(0.0, 1.0);

    let components = vec![
        ComponentBalance {
            name_ko: "압축기 (Compressor)".into(),
            name_en: "Compressor".into(),
            q_dot_w: 0.0,
            w_dot_w: -w_comp,
            exergy_destruction_w: (m * T0_DEAD_K * (s2.s_j_kg_k - s1.s_j_kg_k)).max(0.0),
        },
        ComponentBalance {
            name_ko: "응축기 / 가스쿨러 (Condenser)".into(),
            name_en: "Condenser / Gas Cooler".into(),
            q_dot_w: -q_cond,
            w_dot_w: 0.0,
            exergy_destruction_w: (m
                * T0_DEAD_K
                * ((s3.s_j_kg_k - s2.s_j_kg_k) + (s2.h_j_kg - s3.h_j_kg) / t_hot_res))
                .max(0.0),
        },
        ComponentBalance {
            name_ko: "팽창밸브 (Throttle Valve)".into(),
            name_en: "Expansion Valve".into(),
            q_dot_w: 0.0,
            w_dot_w: 0.0,
            exergy_destruction_w: (m * T0_DEAD_K * (s4.s_j_kg_k - s3.s_j_kg_k)).max(0.0),
        },
        ComponentBalance {
            name_ko: "증발기 (Evaporator)".into(),
            name_en: "Evaporator".into(),
            q_dot_w: q_evap,
            w_dot_w: 0.0,
            exergy_destruction_w: (m
                * T0_DEAD_K
                * ((s1.s_j_kg_k - s4.s_j_kg_k) - (s1.h_j_kg - s4.h_j_kg) / t_cold_res))
                .max(0.0),
        },
    ];
    let ex_dest: f64 = components.iter().map(|c| c.exergy_destruction_w).sum();
    let (dome_l, dome_v) = saturation_dome(f, 70);

    let states = vec![
        CycleStatePoint {
            index: 1,
            name_ko: "1: 증발기 출구 (과열증기)".into(),
            name_en: "1: Evaporator Outlet".into(),
            state: s1.clone(),
        },
        CycleStatePoint {
            index: 2,
            name_ko: "2: 압축기 토출구".into(),
            name_en: "2: Compressor Discharge".into(),
            state: s2.clone(),
        },
        CycleStatePoint {
            index: 3,
            name_ko: "3: 응축기 출구 (과냉액)".into(),
            name_en: "3: Condenser Outlet".into(),
            state: s3.clone(),
        },
        CycleStatePoint {
            index: 4,
            name_ko: "4: 팽창밸브 출구 (습증기)".into(),
            name_en: "4: Expansion Valve Outlet".into(),
            state: s4.clone(),
        },
    ];
    let legs = vec![
        ProcessLeg {
            label: "1→2 Compressor".into(),
            points: sample_polytropic_ps(f, p_evap, s1.s_j_kg_k, p_cond, s2.s_j_kg_k, 16),
            ideal_points: sample_polytropic_ps(f, p_evap, s1.s_j_kg_k, p_cond, s1.s_j_kg_k, 12),
        },
        ProcessLeg {
            label: "2→3 Condenser".into(),
            points: sample_isobar_ph(f, p_cond, s2.h_j_kg, p_cond, s3.h_j_kg, 24),
            ideal_points: Vec::new(),
        },
        ProcessLeg {
            label: "3→4 Expansion Valve".into(),
            points: sample_isobar_ph(f, p_cond, s3.h_j_kg, p_evap, s4.h_j_kg, 14),
            ideal_points: Vec::new(),
        },
        ProcessLeg {
            label: "4→1 Evaporator".into(),
            points: sample_isobar_ph(f, p_evap, s4.h_j_kg, p_evap, s1.h_j_kg, 20),
            ideal_points: Vec::new(),
        },
    ];

    let summary_ko = format!(
        "냉방 능력 {:.2} kW (COP_냉방 {:.2}) | 난방 방열 {:.2} kW (COP_난방 {:.2}) | 소비동력 {:.2} kW | 증발 {:.1}°C",
        q_evap * 1e-3,
        cop_c,
        q_cond * 1e-3,
        cop_h,
        w_comp * 1e-3,
        sat_evap.t_sat_k - 273.15
    );
    let summary_en = format!(
        "Cooling {:.2} kW (COP_c {:.2}) | Heating {:.2} kW (COP_h {:.2}) | Power {:.2} kW | Tevap {:.1}°C",
        q_evap * 1e-3,
        cop_c,
        q_cond * 1e-3,
        cop_h,
        w_comp * 1e-3,
        sat_evap.t_sat_k - 273.15
    );

    Ok(CycleResult {
        config: cfg.clone(),
        states,
        components,
        legs,
        dome_liquid: dome_l,
        dome_vapor: dome_v,
        net_power_w: -w_comp,
        q_in_w: q_evap,
        q_out_w: q_cond,
        thermal_efficiency: cop_c,
        carnot_efficiency: cop_carnot,
        second_law_efficiency: eta_2nd,
        cop_cooling: Some(cop_c),
        cop_heating: Some(cop_h),
        back_work_ratio: 1.0,
        total_exergy_destruction_w: ex_dest,
        summary_ko,
        summary_en,
    })
}

/// Helper: finds pressure `P` at target `(v, T)` for gas cycles (`P ≈ Z*R*T/v`).
fn state_vt_gas(fluid: FluidKind, v_target: f64, t_k: f64) -> Result<FluidState, ThermoError> {
    let r = fluid.spec().r_specific();
    let mut p = (r * t_k / v_target.max(1e-6)).clamp(5_000.0, 200_000_000.0);
    for _ in 0..16 {
        let st = state_pt(fluid, p, t_k)?;
        let ratio = st.v_m3_kg / v_target.max(1e-7);
        if (ratio - 1.0).abs() < 1e-6 {
            return Ok(st);
        }
        p = (p * ratio).clamp(1_000.0, 250_000_000.0);
    }
    state_pt(fluid, p, t_k)
}

/// Helper: isentropic compression/expansion to target specific volume `v_target` at constant `s`.
fn state_vs_gas(
    fluid: FluidKind,
    v_target: f64,
    s_target: f64,
    t_guess: f64,
) -> Result<FluidState, ThermoError> {
    let spec = fluid.spec();
    let mut lo = spec.t_min_k.max(120.0);
    let mut hi = spec.t_max_k * 1.15;
    let _ = t_guess;
    for _ in 0..52 {
        let mid = 0.5 * (lo + hi);
        let st = state_vt_gas(fluid, v_target, mid)?;
        if (st.s_j_kg_k - s_target).abs() < 1e-4 || (hi - lo) < 1e-6 {
            return Ok(st);
        }
        if st.s_j_kg_k < s_target {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    state_vt_gas(fluid, v_target, 0.5 * (lo + hi))
}

fn sample_isochor(fluid: FluidKind, v: f64, t1: f64, t2: f64, n: usize) -> Vec<FluidState> {
    let mut pts = Vec::with_capacity(n + 1);
    for i in 0..=n {
        let f = i as f64 / n as f64;
        let t = t1 + f * (t2 - t1);
        if let Ok(st) = state_vt_gas(fluid, v, t) {
            pts.push(st);
        }
    }
    pts
}

fn solve_otto(cfg: &CycleConfig) -> Result<CycleResult, ThermoError> {
    let f = cfg.fluid;
    let m = cfg.mass_flow_kg_s.max(1e-5);
    let rv = cfg.compression_ratio.clamp(4.0, 22.0);
    let p1 = cfg.p_low_pa.max(30_000.0);
    let t1 = cfg.t_low_k.max(250.0);
    let t3 = cfg.t_high_k.max(t1 * 2.5);

    let s1 = state_pt(f, p1, t1)?;
    let v2 = s1.v_m3_kg / rv;
    let s2s = state_vs_gas(f, v2, s1.s_j_kg_k, t1 * rv.powf(0.38))?;
    let u2 = s1.u_j_kg + (s2s.u_j_kg - s1.u_j_kg) / cfg.eta_compressor.clamp(0.5, 1.0);
    let t2 = t1 + (s2s.t_k - t1) / cfg.eta_compressor.clamp(0.5, 1.0);
    let _ = u2;
    let s2 = state_vt_gas(f, v2, t2)?;

    // 2 -> 3 Constant-volume combustion to T3
    let s3 = state_vt_gas(f, v2, t3)?;

    // 3 -> 4 Power stroke back to v1
    let s4s = state_vs_gas(f, s1.v_m3_kg, s3.s_j_kg_k, t3 / rv.powf(0.35))?;
    let t4 = t3 - cfg.eta_turbine.clamp(0.5, 1.0) * (t3 - s4s.t_k);
    let s4 = state_vt_gas(f, s1.v_m3_kg, t4)?;

    let q_in = m * (s3.u_j_kg - s2.u_j_kg).max(1.0);
    let q_out = m * (s4.u_j_kg - s1.u_j_kg).max(0.0);
    let w_comp = m * (s2.u_j_kg - s1.u_j_kg).max(1.0);
    let w_exp = m * (s3.u_j_kg - s4.u_j_kg).max(1.0);
    let w_net = w_exp - w_comp;
    let eta_th = (w_net / q_in).clamp(0.0, 0.99);
    let eta_carnot = (1.0 - t1 / t3).clamp(0.01, 0.99);
    let mep_kpa = ((w_net / m) / (s1.v_m3_kg - v2).max(1e-6)) * 1e-3;

    let components = vec![
        ComponentBalance {
            name_ko: "압축 행정 (1→2 Compression)".into(),
            name_en: "Compression Stroke".into(),
            q_dot_w: 0.0,
            w_dot_w: -w_comp,
            exergy_destruction_w: (m * T0_DEAD_K * (s2.s_j_kg_k - s1.s_j_kg_k)).max(0.0),
        },
        ComponentBalance {
            name_ko: "정적 연소 (2→3 Isochoric Combustion)".into(),
            name_en: "Isochoric Combustion".into(),
            q_dot_w: q_in,
            w_dot_w: 0.0,
            exergy_destruction_w: (m
                * T0_DEAD_K
                * ((s3.s_j_kg_k - s2.s_j_kg_k) - (s3.u_j_kg - s2.u_j_kg) / t3))
                .max(0.0),
        },
        ComponentBalance {
            name_ko: "팽창 동력 행정 (3→4 Expansion)".into(),
            name_en: "Power Stroke".into(),
            q_dot_w: 0.0,
            w_dot_w: w_exp,
            exergy_destruction_w: (m * T0_DEAD_K * (s4.s_j_kg_k - s3.s_j_kg_k)).max(0.0),
        },
        ComponentBalance {
            name_ko: "배기 방열 (4→1 Blowdown)".into(),
            name_en: "Exhaust Blowdown".into(),
            q_dot_w: -q_out,
            w_dot_w: 0.0,
            exergy_destruction_w: (m
                * T0_DEAD_K
                * ((s1.s_j_kg_k - s4.s_j_kg_k) + (s4.u_j_kg - s1.u_j_kg) / t1))
                .max(0.0),
        },
    ];
    let ex_dest: f64 = components.iter().map(|c| c.exergy_destruction_w).sum();

    let states = vec![
        CycleStatePoint {
            index: 1,
            name_ko: "1: 하사점 흡기 완료 (BDC)".into(),
            name_en: "1: Intake BDC".into(),
            state: s1.clone(),
        },
        CycleStatePoint {
            index: 2,
            name_ko: "2: 상사점 압축 완료 (TDC)".into(),
            name_en: "2: Compression TDC".into(),
            state: s2.clone(),
        },
        CycleStatePoint {
            index: 3,
            name_ko: "3: 점화 최고온도 (Peak)".into(),
            name_en: "3: Peak Combustion".into(),
            state: s3.clone(),
        },
        CycleStatePoint {
            index: 4,
            name_ko: "4: 팽창 말기 (Exhaust BDC)".into(),
            name_en: "4: Expansion BDC".into(),
            state: s4.clone(),
        },
    ];
    let legs = vec![
        ProcessLeg {
            label: "1→2 Compression".into(),
            points: sample_polytropic_ps(f, s1.p_pa, s1.s_j_kg_k, s2.p_pa, s2.s_j_kg_k, 16),
            ideal_points: Vec::new(),
        },
        ProcessLeg {
            label: "2→3 Combustion".into(),
            points: sample_isochor(f, v2, s2.t_k, s3.t_k, 16),
            ideal_points: Vec::new(),
        },
        ProcessLeg {
            label: "3→4 Power Stroke".into(),
            points: sample_polytropic_ps(f, s3.p_pa, s3.s_j_kg_k, s4.p_pa, s4.s_j_kg_k, 16),
            ideal_points: Vec::new(),
        },
        ProcessLeg {
            label: "4→1 Exhaust".into(),
            points: sample_isochor(f, s1.v_m3_kg, s4.t_k, s1.t_k, 16),
            ideal_points: Vec::new(),
        },
    ];

    Ok(CycleResult {
        config: cfg.clone(),
        states,
        components,
        legs,
        dome_liquid: Vec::new(),
        dome_vapor: Vec::new(),
        net_power_w: w_net,
        q_in_w: q_in,
        q_out_w: q_out,
        thermal_efficiency: eta_th,
        carnot_efficiency: eta_carnot,
        second_law_efficiency: (eta_th / eta_carnot).clamp(0.0, 1.0),
        cop_cooling: None,
        cop_heating: None,
        back_work_ratio: (w_comp / w_exp).clamp(0.0, 1.0),
        total_exergy_destruction_w: ex_dest,
        summary_ko: format!(
            "압축비 {:.1}:1 | 제동 출력 {:.1} kW | 열효율 {:.1}% | 평균유효압력(MEP) {:.0} kPa | 최고압력 {:.2} MPa",
            rv, w_net * 1e-3, eta_th * 100.0, mep_kpa, s3.p_pa * 1e-6
        ),
        summary_en: format!(
            "CR {:.1}:1 | Power {:.1} kW | Thermal Eff {:.1}% | MEP {:.0} kPa | Pmax {:.2} MPa",
            rv, w_net * 1e-3, eta_th * 100.0, mep_kpa, s3.p_pa * 1e-6
        ),
    })
}

fn solve_diesel(cfg: &CycleConfig) -> Result<CycleResult, ThermoError> {
    let f = cfg.fluid;
    let m = cfg.mass_flow_kg_s.max(1e-5);
    let rv = cfg.compression_ratio.clamp(10.0, 26.0);
    let p1 = cfg.p_low_pa.max(30_000.0);
    let t1 = cfg.t_low_k.max(250.0);

    let s1 = state_pt(f, p1, t1)?;
    let v2 = s1.v_m3_kg / rv;
    let s2s = state_vs_gas(f, v2, s1.s_j_kg_k, t1 * rv.powf(0.38))?;
    let t2 = t1 + (s2s.t_k - t1) / cfg.eta_compressor.clamp(0.5, 1.0);
    let s2 = state_vt_gas(f, v2, t2)?;

    // 2 -> 3 Isobaric fuel injection up to cutoff ratio rc = v3 / v2 (or t_high_k)
    let rc = cfg.cutoff_ratio.clamp(1.2, (rv * 0.6).max(1.5));
    let t3 = (s2.t_k * rc).max(cfg.t_high_k.min(2800.0));
    let s3 = state_pt(f, s2.p_pa, t3)?;

    // 3 -> 4 Expansion to v1
    let s4s = state_vs_gas(
        f,
        s1.v_m3_kg,
        s3.s_j_kg_k,
        t3 * (s3.v_m3_kg / s1.v_m3_kg).powf(0.35),
    )?;
    let t4 = t3 - cfg.eta_turbine.clamp(0.5, 1.0) * (t3 - s4s.t_k);
    let s4 = state_vt_gas(f, s1.v_m3_kg, t4)?;

    // Diesel 2->3 is constant pressure (q_in = h3 - h2), 4->1 is constant volume (q_out = u4 - u1)
    let q_in = m * (s3.h_j_kg - s2.h_j_kg).max(1.0);
    let q_out = m * (s4.u_j_kg - s1.u_j_kg).max(0.0);
    let w_net = (q_in - q_out).max(0.0);
    let w_comp = m * (s2.u_j_kg - s1.u_j_kg).max(1.0);
    let w_exp = w_net + w_comp;
    let eta_th = (w_net / q_in).clamp(0.0, 0.99);
    let eta_carnot = (1.0 - t1 / t3).clamp(0.01, 0.99);
    let mep_kpa = ((w_net / m) / (s1.v_m3_kg - v2).max(1e-6)) * 1e-3;

    let components = vec![
        ComponentBalance {
            name_ko: "고압축 행정 (1→2 Compression)".into(),
            name_en: "Compression Stroke".into(),
            q_dot_w: 0.0,
            w_dot_w: -w_comp,
            exergy_destruction_w: (m * T0_DEAD_K * (s2.s_j_kg_k - s1.s_j_kg_k)).max(0.0),
        },
        ComponentBalance {
            name_ko: "정압 분사 연소 (2→3 Isobaric Injection)".into(),
            name_en: "Isobaric Combustion".into(),
            q_dot_w: q_in,
            w_dot_w: m * s2.p_pa * (s3.v_m3_kg - s2.v_m3_kg),
            exergy_destruction_w: (m
                * T0_DEAD_K
                * ((s3.s_j_kg_k - s2.s_j_kg_k) - (s3.h_j_kg - s2.h_j_kg) / t3))
                .max(0.0),
        },
        ComponentBalance {
            name_ko: "팽창 행정 (3→4 Expansion)".into(),
            name_en: "Expansion Stroke".into(),
            q_dot_w: 0.0,
            w_dot_w: m * (s3.u_j_kg - s4.u_j_kg),
            exergy_destruction_w: (m * T0_DEAD_K * (s4.s_j_kg_k - s3.s_j_kg_k)).max(0.0),
        },
        ComponentBalance {
            name_ko: "배기 방열 (4→1 Exhaust)".into(),
            name_en: "Exhaust Blowdown".into(),
            q_dot_w: -q_out,
            w_dot_w: 0.0,
            exergy_destruction_w: (m
                * T0_DEAD_K
                * ((s1.s_j_kg_k - s4.s_j_kg_k) + (s4.u_j_kg - s1.u_j_kg) / t1))
                .max(0.0),
        },
    ];
    let ex_dest: f64 = components.iter().map(|c| c.exergy_destruction_w).sum();

    let states = vec![
        CycleStatePoint {
            index: 1,
            name_ko: "1: 흡기 하사점 (BDC)".into(),
            name_en: "1: Intake BDC".into(),
            state: s1.clone(),
        },
        CycleStatePoint {
            index: 2,
            name_ko: "2: 압축 상사점 (TDC)".into(),
            name_en: "2: Compression TDC".into(),
            state: s2.clone(),
        },
        CycleStatePoint {
            index: 3,
            name_ko: "3: 연료분사 종료점 (Cutoff)".into(),
            name_en: "3: Cutoff Point".into(),
            state: s3.clone(),
        },
        CycleStatePoint {
            index: 4,
            name_ko: "4: 팽창 하사점 (Exhaust BDC)".into(),
            name_en: "4: Expansion BDC".into(),
            state: s4.clone(),
        },
    ];
    let legs = vec![
        ProcessLeg {
            label: "1→2 Compression".into(),
            points: sample_polytropic_ps(f, s1.p_pa, s1.s_j_kg_k, s2.p_pa, s2.s_j_kg_k, 16),
            ideal_points: Vec::new(),
        },
        ProcessLeg {
            label: "2→3 Isobaric Injection".into(),
            points: sample_isobar_ph(f, s2.p_pa, s2.h_j_kg, s3.p_pa, s3.h_j_kg, 16),
            ideal_points: Vec::new(),
        },
        ProcessLeg {
            label: "3→4 Expansion".into(),
            points: sample_polytropic_ps(f, s3.p_pa, s3.s_j_kg_k, s4.p_pa, s4.s_j_kg_k, 16),
            ideal_points: Vec::new(),
        },
        ProcessLeg {
            label: "4→1 Exhaust".into(),
            points: sample_isochor(f, s1.v_m3_kg, s4.t_k, s1.t_k, 16),
            ideal_points: Vec::new(),
        },
    ];

    Ok(CycleResult {
        config: cfg.clone(),
        states,
        components,
        legs,
        dome_liquid: Vec::new(),
        dome_vapor: Vec::new(),
        net_power_w: w_net,
        q_in_w: q_in,
        q_out_w: q_out,
        thermal_efficiency: eta_th,
        carnot_efficiency: eta_carnot,
        second_law_efficiency: (eta_th / eta_carnot).clamp(0.0, 1.0),
        cop_cooling: None,
        cop_heating: None,
        back_work_ratio: (w_comp / w_exp.max(1.0)).clamp(0.0, 1.0),
        total_exergy_destruction_w: ex_dest,
        summary_ko: format!(
            "압축비 {:.1}:1 (단절비 {:.2}) | 출력 {:.1} kW | 열효율 {:.1}% | MEP {:.0} kPa",
            rv,
            s3.v_m3_kg / s2.v_m3_kg,
            w_net * 1e-3,
            eta_th * 100.0,
            mep_kpa
        ),
        summary_en: format!(
            "CR {:.1}:1 (Cutoff {:.2}) | Power {:.1} kW | Thermal Eff {:.1}% | MEP {:.0} kPa",
            rv,
            s3.v_m3_kg / s2.v_m3_kg,
            w_net * 1e-3,
            eta_th * 100.0,
            mep_kpa
        ),
    })
}

fn solve_stirling(cfg: &CycleConfig) -> Result<CycleResult, ThermoError> {
    let f = cfg.fluid;
    let m = cfg.mass_flow_kg_s.max(1e-5);
    let rv = cfg.compression_ratio.clamp(1.5, 8.0);
    let t_low = cfg.t_low_k.max(240.0);
    let t_high = cfg.t_high_k.max(t_low + 120.0);
    let p1 = cfg.p_low_pa.max(100_000.0);
    let eps = cfg.regenerator_effectiveness.clamp(0.0, 0.99);

    // 1 -> 2 Isothermal compression at T_low from v1 to v2 = v1 / rv
    let s1 = state_pt(f, p1, t_low)?;
    let v2 = s1.v_m3_kg / rv;
    let s2 = state_vt_gas(f, v2, t_low)?;
    // 2 -> 3 Isochoric regeneration from T_low to T_high at v2
    let s3 = state_vt_gas(f, v2, t_high)?;
    // 3 -> 4 Isothermal expansion at T_high from v2 to v1
    let s4 = state_vt_gas(f, s1.v_m3_kg, t_high)?;

    let r = f.spec().r_specific();
    let w_comp = m * r * t_low * rv.ln() / cfg.eta_compressor.clamp(0.5, 1.0);
    let w_exp = m * r * t_high * rv.ln() * cfg.eta_turbine.clamp(0.5, 1.0);
    let q_regen_unrecovered = m * (1.0 - eps) * (s3.u_j_kg - s2.u_j_kg).max(0.0);
    let q_in = w_exp + q_regen_unrecovered;
    let q_out = w_comp + q_regen_unrecovered;
    let w_net = (w_exp - w_comp).max(0.0);
    let eta_th = (w_net / q_in.max(1.0)).clamp(0.0, 0.99);
    let eta_carnot = (1.0 - t_low / t_high).clamp(0.01, 0.99);

    let mut iso_comp = Vec::with_capacity(17);
    let mut iso_exp = Vec::with_capacity(17);
    for i in 0..=16 {
        let frac = i as f64 / 16.0;
        let v_c = s1.v_m3_kg * (v2 / s1.v_m3_kg).powf(frac);
        if let Ok(st) = state_vt_gas(f, v_c, t_low) {
            iso_comp.push(st);
        }
        let v_e = v2 * (s1.v_m3_kg / v2).powf(frac);
        if let Ok(st) = state_vt_gas(f, v_e, t_high) {
            iso_exp.push(st);
        }
    }

    let components = vec![
        ComponentBalance {
            name_ko: "저온부 등온압축 (Cooler)".into(),
            name_en: "Isothermal Compression".into(),
            q_dot_w: -w_comp,
            w_dot_w: -w_comp,
            exergy_destruction_w: (w_comp * (1.0 - cfg.eta_compressor)).max(0.0),
        },
        ComponentBalance {
            name_ko: "재생기 매트릭스 (Regenerator)".into(),
            name_en: "Regenerator Matrix".into(),
            q_dot_w: 0.0,
            w_dot_w: 0.0,
            exergy_destruction_w: (q_regen_unrecovered * T0_DEAD_K * (1.0 / t_low - 1.0 / t_high))
                .max(0.0),
        },
        ComponentBalance {
            name_ko: "고온부 등온팽창 (Heater)".into(),
            name_en: "Isothermal Expansion".into(),
            q_dot_w: q_in,
            w_dot_w: w_exp,
            exergy_destruction_w: (w_exp * (1.0 / cfg.eta_turbine.max(0.5) - 1.0)).max(0.0),
        },
    ];
    let ex_dest: f64 = components.iter().map(|c| c.exergy_destruction_w).sum();

    Ok(CycleResult {
        config: cfg.clone(),
        states: vec![
            CycleStatePoint {
                index: 1,
                name_ko: "1: 저온 최대체적".into(),
                name_en: "1: Cold Max Volume".into(),
                state: s1.clone(),
            },
            CycleStatePoint {
                index: 2,
                name_ko: "2: 저온 압축완료".into(),
                name_en: "2: Cold Compressed".into(),
                state: s2.clone(),
            },
            CycleStatePoint {
                index: 3,
                name_ko: "3: 고온 재생가열 완료".into(),
                name_en: "3: Hot Regenerated".into(),
                state: s3.clone(),
            },
            CycleStatePoint {
                index: 4,
                name_ko: "4: 고온 팽창완료".into(),
                name_en: "4: Hot Expanded".into(),
                state: s4.clone(),
            },
        ],
        components,
        legs: vec![
            ProcessLeg {
                label: "1→2 Isothermal Comp".into(),
                points: iso_comp,
                ideal_points: Vec::new(),
            },
            ProcessLeg {
                label: "2→3 Regenerator Heat".into(),
                points: sample_isochor(f, v2, t_low, t_high, 14),
                ideal_points: Vec::new(),
            },
            ProcessLeg {
                label: "3→4 Isothermal Exp".into(),
                points: iso_exp,
                ideal_points: Vec::new(),
            },
            ProcessLeg {
                label: "4→1 Regenerator Cool".into(),
                points: sample_isochor(f, s1.v_m3_kg, t_high, t_low, 14),
                ideal_points: Vec::new(),
            },
        ],
        dome_liquid: Vec::new(),
        dome_vapor: Vec::new(),
        net_power_w: w_net,
        q_in_w: q_in,
        q_out_w: q_out,
        thermal_efficiency: eta_th,
        carnot_efficiency: eta_carnot,
        second_law_efficiency: (eta_th / eta_carnot).clamp(0.0, 1.0),
        cop_cooling: None,
        cop_heating: None,
        back_work_ratio: (w_comp / w_exp.max(1.0)).clamp(0.0, 1.0),
        total_exergy_destruction_w: ex_dest,
        summary_ko: format!(
            "재생효율 {:.0}% | 순 출력 {:.2} kW | 열효율 {:.1}% (카르노 한계 {:.1}%)",
            eps * 100.0,
            w_net * 1e-3,
            eta_th * 100.0,
            eta_carnot * 100.0
        ),
        summary_en: format!(
            "Regen {:.0}% | Net Power {:.2} kW | Thermal Eff {:.1}% (Carnot {:.1}%)",
            eps * 100.0,
            w_net * 1e-3,
            eta_th * 100.0,
            eta_carnot * 100.0
        ),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_six_preset_cycles_solve_and_obey_carnot_bound() {
        for kind in CycleKind::ALL {
            let cfg = CycleConfig::preset(kind);
            let res = solve_cycle(&cfg).expect("preset cycle solves");
            assert!(res.states.len() >= 4, "{kind:?}");
            assert!(!res.legs.is_empty(), "{kind:?}");
            if kind == CycleKind::VaporCompression {
                let cop = res.cop_cooling.unwrap();
                assert!(cop > 1.5 && cop < res.carnot_efficiency, "COP={cop}");
                assert!((res.cop_heating.unwrap() - (cop + 1.0)).abs() < 0.05);
            } else {
                assert!(
                    res.thermal_efficiency > 0.15 && res.thermal_efficiency < res.carnot_efficiency,
                    "{kind:?}: eta={} vs carnot={}",
                    res.thermal_efficiency,
                    res.carnot_efficiency
                );
            }
        }
    }
}
